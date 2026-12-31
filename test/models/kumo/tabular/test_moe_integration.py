# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from train.kumo.tabular.optim import BatchedMuon, configure_moe_optimizers
from train.kumo.tabular.train_moe import (
    bias_rate_at_step,
    build_parser,
    format_router_diagnostics,
    save_checkpoint,
    step_router_biases,
)

import sdm
import sdm.processing as sp
from sdm import CategoricalTensor, Stype, TableTensor, Task
from sdm.models.kumo.tabular import (
    estimate_fit_batch_size,
    estimate_predict_batch_size,
)
from sdm.models.kumo.tabular.model import _KumoTabular
from sdm.models.kumo.tabular.moe import _KumoTabularMoE, upcycle_kumo_network
from sdm.testing import withCUDA


def _make_tiny_dense_network(
    *,
    task: Task,
    device: torch.device,
) -> _KumoTabular:
    network = _KumoTabular(
        num_classes=10 if task == Task.classification else 0,
        num_quantiles=999 if task == Task.regression else 0,
        cell_channels=16,
        num_embedding_layers=2,
        num_embedding_heads=2,
        num_inducing_points=8,
        group_size=2,
        num_frequencies=4,
        num_readout_tokens=2,
        icl_channels=32,
        num_icl_layers=4,
        num_icl_heads=4,
        num_icl_key_value_heads_for_query=None,
        device=device,
    )
    gen = torch.Generator(device="cpu").manual_seed(7)
    with torch.no_grad():
        for param in network.parameters():
            noise = torch.randn(
                param.shape,
                generator=gen,
                dtype=torch.float32,
            ).mul_(0.05)
            param.copy_(noise.to(device=param.device, dtype=param.dtype))
    return network


def _recipe() -> sp.Recipe:
    return sp.Recipe(
        features=[sp.ToNumerical()],
        target=sp.StypeDispatch(numerical=sp.Standardize()),
        output=[sp.AverageEstimators()],
    )


def _train_upcycled_network(
    *,
    dense: _KumoTabular,
    task: Task,
    device: torch.device,
) -> _KumoTabularMoE:
    moe_layers = (2, 3)
    num_experts = 4
    top_k = 2

    zero_noise = upcycle_kumo_network(
        dense,
        moe_layers=moe_layers,
        num_routed_experts=num_experts,
        top_k=top_k,
        routed_init_scale=0.5,
        noise_std=0.0,
        generator=torch.Generator(device="cpu").manual_seed(11),
    ).eval()
    dense.eval()

    gen_data = torch.Generator(device="cpu").manual_seed(23)
    x = torch.randn(2, 24, 4, generator=gen_data).to(device)
    cat_mask = torch.zeros(2, 4, dtype=torch.bool, device=device)
    train_rows = 16
    if task == Task.classification:
        signal = (x[..., 0] + 0.5 * x[..., 1] > 0.0).long()
        y_ctx = signal[:, :train_rows]
        y_qry = signal[:, train_rows:]
    else:
        reg_signal = 1.5 * x[..., 0] - 0.75 * x[..., 1]
        y_ctx = reg_signal[:, :train_rows]
        y_qry = reg_signal[:, train_rows:]

    with torch.no_grad():
        torch.testing.assert_close(
            zero_noise(x, y_ctx, cat_mask),
            dense(x, y_ctx, cat_mask),
            rtol=1e-5,
            atol=1e-5,
        )

    model = upcycle_kumo_network(
        dense,
        moe_layers=moe_layers,
        num_routed_experts=num_experts,
        top_k=top_k,
        routed_init_scale=0.5,
        noise_std=0.01,
        generator=torch.Generator(device="cpu").manual_seed(99),
    )
    model.set_train_scope("moe_only")
    model.train()

    frozen_before = {
        name: param.detach().clone()
        for name, param in model.named_parameters()
        if not param.requires_grad
    }
    assert len(frozen_before) > 0

    _, first_moe = next(model.iter_moe_modules())
    initial_expert_gap = float(
        (first_moe.w1[0] - first_moe.w1[1]).float().norm().item()
    )

    max_steps = 10
    optimizers, schedulers = configure_moe_optimizers(
        model,
        lr=3e-3,
        router_lr_mult=5.0,
        warmup_proportion=0.1,
        max_steps=max_steps,
        lr_end_factor=0.1,
    )
    assert any(isinstance(opt, BatchedMuon) for opt in optimizers)

    quantile_levels = torch.linspace(0.001, 0.999, 999, device=device)
    losses: list[float] = []
    saw_active_bias_rate = False
    saw_frozen_bias_rate = False

    for step in range(max_steps):
        for opt in optimizers:
            opt.zero_grad(set_to_none=True)
        for _, moe in model.iter_moe_modules():
            moe.router.reset_step_load()

        out = model.forward_train(x=x, y=y_ctx, categorical_mask=cat_mask)
        out_fp32 = out.float()
        if task == Task.classification:
            present = F.one_hot(y_ctx, num_classes=out_fp32.size(-1)).any(
                dim=-2
            )
            masked = out_fp32.masked_fill(
                ~present.unsqueeze(-2),
                torch.finfo(out_fp32.dtype).min,
            )
            loss = F.cross_entropy(masked.flatten(0, -2), y_qry.flatten())
        else:
            diff = y_qry.unsqueeze(-1) - out_fp32
            loss = torch.maximum(
                quantile_levels * diff,
                (quantile_levels - 1) * diff,
            ).mean()

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        for opt in optimizers:
            opt.step()

        rate = bias_rate_at_step(
            step,
            max_steps=max_steps,
            base_rate=2e-3,
            freeze_proportion=0.8,
        )
        if rate > 0.0:
            saw_active_bias_rate = True
        else:
            saw_frozen_bias_rate = True

        loads = step_router_biases(model, rate=rate, world_size=1)
        diagnostics = format_router_diagnostics(model, global_loads=loads)
        assert "L02:" in diagnostics
        assert "L03:" in diagnostics

        for sch in schedulers:
            sch.step()
        losses.append(float(loss.detach().item()))

    assert saw_active_bias_rate
    assert saw_frozen_bias_rate
    assert losses[-1] < losses[0]

    for name, param in model.named_parameters():
        if not param.requires_grad:
            assert torch.equal(param, frozen_before[name]), name

    final_expert_gap = float(
        (first_moe.w1[0] - first_moe.w1[1]).float().norm().item()
    )
    assert final_expert_gap != initial_expert_gap

    for _, moe in model.iter_moe_modules():
        bias_mean = float(moe.router.expert_bias.mean().abs().item())
        assert bias_mean < 1e-6

    return model


@withCUDA
def test_end_to_end_upcycle_train_save_reload_and_predict(
    device: torch.device,
    tmp_path: Path,
) -> None:
    # Verify full lifecycle using tiny dense networks for fast optimization,
    # then verify public KumoTabularMoE.from_checkpoint multi-task reload,
    # forward vs fit/predict parity, ECOC >10 classes, batching, and compile.
    for task in (Task.classification, Task.regression):
        dense = _make_tiny_dense_network(task=task, device=device)
        _train_upcycled_network(dense=dense, task=task, device=device)

    # Build standalone Small MoE checkpoints for both tasks and reload through
    # public sdm.models.KumoTabularMoE.from_checkpoint.
    cls_base = sdm.models.KumoTabular(
        task="classification",
        size="small",
        pretrained=False,
        device=device,
    )
    reg_base = sdm.models.KumoTabular(
        task="regression",
        size="small",
        pretrained=False,
        device=device,
    )
    gen = torch.Generator(device="cpu").manual_seed(31)
    for model in (cls_base, reg_base):
        with torch.no_grad():
            for param in model.parameters():
                if not param.any():
                    noise = torch.randn(
                        param.shape,
                        generator=gen,
                        dtype=torch.float32,
                    ).mul_(0.02)
                    param.copy_(
                        noise.to(device=param.device, dtype=param.dtype)
                    )

    cls_dense_net = cls_base.models["classification"]
    reg_dense_net = reg_base.models["regression"]
    assert isinstance(cls_dense_net, _KumoTabular)
    assert isinstance(reg_dense_net, _KumoTabular)

    moe_layers = (8, 9, 10, 11)
    cls_moe_net = upcycle_kumo_network(
        cls_dense_net,
        moe_layers=moe_layers,
        num_routed_experts=8,
        top_k=2,
        noise_std=0.01,
        generator=torch.Generator(device="cpu").manual_seed(41),
    )
    reg_moe_net = upcycle_kumo_network(
        reg_dense_net,
        moe_layers=moe_layers,
        num_routed_experts=8,
        top_k=2,
        noise_std=0.01,
        generator=torch.Generator(device="cpu").manual_seed(42),
    )

    moe_cfg: dict[str, Any] = {
        "moe_layers": moe_layers,
        "num_routed_experts": 8,
        "top_k": 2,
    }
    cls_ckpt = tmp_path / "ckpt-cls-moe.pt"
    reg_ckpt = tmp_path / "ckpt-reg-moe.pt"
    save_checkpoint(
        cls_ckpt,
        {
            "model": cls_moe_net.state_dict(),
            "task": "classification",
            "size": "small",
            "precision": "fp32",
            "moe_config": moe_cfg,
        },
    )
    save_checkpoint(
        reg_ckpt,
        {
            "model": reg_moe_net.state_dict(),
            "task": "regression",
            "size": "small",
            "precision": "fp32",
            "moe_config": moe_cfg,
        },
    )

    reloaded = sdm.models.KumoTabularMoE.from_checkpoint(
        {
            "classification": cls_ckpt,
            "regression": reg_ckpt,
        },
        device=device,
    )
    assert reloaded.size == "small"
    assert reloaded.moe_layers == moe_layers
    assert reloaded.num_routed_experts == 8
    assert reloaded.top_k == 2

    # Classification (including >10 ECOC classes) forward vs fit/predict.
    x_all = TableTensor.from_tensor(
        torch.randn(20, 4, generator=gen).to(device)
    )
    x_ctx, x_qry = x_all.split([16, 4], dim=0)
    y_ecoc = TableTensor(
        columns={Stype.categorical: ("target",)},
        categorical=CategoricalTensor(
            code=torch.arange(16, device=device).remainder(12).unsqueeze(-1),
            categories=(torch.arange(12, device=device),),
        ),
    )
    direct_cls = reloaded(
        x_ctx,
        y_ecoc,
        x_qry,
        recipe=_recipe(),
        generator=torch.Generator(device=device).manual_seed(5),
    )
    reloaded.fit(
        x_ctx,
        y_ecoc,
        recipe=_recipe(),
        generator=torch.Generator(device=device).manual_seed(5),
    )
    cached_cls = reloaded.predict(x_qry)
    assert cached_cls.shape == (4, 12)
    torch.testing.assert_close(
        cached_cls.numerical,
        direct_cls.numerical,
        rtol=1e-4,
        atol=1e-4,
    )

    # Regression forward vs fit/predict.
    y_reg = TableTensor.from_tensor(
        torch.linspace(-1.0, 1.0, 16, device=device).unsqueeze(-1)
    )
    direct_reg = reloaded(x_ctx, y_reg, x_qry, recipe=_recipe())
    reloaded.fit(x_ctx, y_reg, recipe=_recipe())
    cached_reg = reloaded.predict(x_qry)
    assert cached_reg.shape == (4, 999)
    torch.testing.assert_close(
        cached_reg.numerical,
        direct_reg.numerical,
        rtol=1e-4,
        atol=1e-4,
    )

    # Batch-size estimation and fullgraph eager compile on public model.
    assert (
        estimate_fit_batch_size(
            reloaded,
            x_ctx,
            y_reg,
            memory_budget=2**30,
            num_estimators=8,
        )
        >= 1
    )
    assert (
        estimate_predict_batch_size(
            reloaded,
            x_ctx,
            y_reg,
            memory_budget=2**30,
            num_estimators=8,
        )
        >= 1
    )

    single_reg = sdm.models.KumoTabularMoE.from_checkpoint(
        reg_ckpt,
        device=device,
    )
    single_reg.compile(fullgraph=True, backend="eager")
    compiled_reg = single_reg(x_ctx, y_reg, x_qry, recipe=_recipe())
    torch.testing.assert_close(
        compiled_reg.numerical,
        direct_reg.numerical,
        rtol=1e-4,
        atol=1e-4,
    )


def test_cli_documented_invocations_parse_cleanly() -> None:
    parser = build_parser()
    var_len = parser.parse_args(
        [
            "--task",
            "classification",
            "--size",
            "small",
            "--output",
            "ckpt-kumo-small-classification-moe.pt",
            "--checkpoint-dir",
            "checkpoints/small-classification-moe",
        ]
    )
    assert var_len.task == Task.classification
    assert var_len.min_rows == 400
    assert var_len.max_rows == 10_240
    assert var_len.replay_small is True
    assert var_len.precision == "auto"

    compiled = parser.parse_args(
        [
            "--task",
            "regression",
            "--size",
            "small",
            "--min-rows",
            "1024",
            "--max-rows",
            "1024",
            "--mem-preserve-threshold",
            "0",
            "--compile",
            "--output",
            "ckpt-kumo-small-regression-moe.pt",
        ]
    )
    assert compiled.task == Task.regression
    assert compiled.compile is True
    assert compiled.min_rows == 1024
    assert compiled.max_rows == 1024
