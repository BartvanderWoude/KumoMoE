# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import functools
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor
from torch.nn import Embedding, Linear
from train.kumo.tabular import train_moe
from train.kumo.tabular.loader import MAX_COLUMNS_LADDER
from train.kumo.tabular.train_moe import (
    _init_moe_model,
    bias_rate_at_step,
    build_parser,
    format_router_diagnostics,
    main,
    parse_moe_layers,
    resolve_precision,
    save_checkpoint,
    step_router_biases,
)

from sdm import CategoricalTensor, Stype, TableTensor, Task
from sdm.models.kumo.tabular.model import MODEL_KWARGS, _KumoTabular
from sdm.models.kumo.tabular.moe import (
    DEFAULT_MOE_LAYERS,
    KumoTabularMoE,
    _KumoTabularMoE,
    upcycle_kumo_network,
)
from sdm.testing import withCUDA


class _OneHotLinear(Linear):
    def forward(self, input: Tensor) -> Tensor:  # noqa: A002
        encoded = F.one_hot(input, num_classes=self.in_features)
        return super().forward(encoded.to(self.weight.dtype))


def _make_compact_moe(
    *,
    num_classes: int = 4,
    num_quantiles: int = 7,
    moe_layers: tuple[int, ...] = (2, 3),
    num_routed_experts: int = 4,
    top_k: int = 2,
    device: torch.device,
) -> _KumoTabularMoE:
    dense = _KumoTabular(
        num_classes=num_classes,
        num_quantiles=num_quantiles,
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
        device=device,
    )
    with torch.no_grad():
        for param in dense.parameters():
            if not param.any():
                torch.nn.init.normal_(param, std=0.05)
    generator = torch.Generator(device="cpu").manual_seed(7)
    return upcycle_kumo_network(
        dense,
        moe_layers=moe_layers,
        num_routed_experts=num_routed_experts,
        top_k=top_k,
        noise_std=0.01,
        generator=generator,
    ).train()


def _save_synthetic_small_dense_checkpoint(
    path: Path,
    *,
    task: Task,
    use_onehot_y_emb: bool = False,
) -> _KumoTabular:
    dense = _KumoTabular(
        num_classes=10 if task == Task.classification else 0,
        num_quantiles=999 if task == Task.regression else 0,
        device="cpu",
        **MODEL_KWARGS["small"],
    )
    if use_onehot_y_emb and task == Task.classification:
        for block in (dense.row_embedding, dense.icl_block):
            assert isinstance(block.y_emb, Embedding)
            onehot = _OneHotLinear(
                in_features=block.y_emb.num_embeddings,
                out_features=block.y_emb.embedding_dim,
            )
            with torch.no_grad():
                torch.nn.init.normal_(onehot.weight, std=0.05)
                torch.nn.init.normal_(onehot.bias, std=0.05)
            block.y_emb = onehot
    save_checkpoint(
        path,
        {
            "model": dense.state_dict(),
            "task": task.value,
            "size": "small",
            "precision": "fp32",
        },
    )
    return dense


def _eval_tables() -> tuple[
    TableTensor, TableTensor, TableTensor, TableTensor
]:
    numerical = torch.tensor(
        [
            [1.0, -2.0, 0.5],
            [2.0, -1.0, 1.5],
            [3.0, 0.5, -0.5],
            [4.0, 1.5, -1.5],
            [2.5, 0.0, 0.25],
            [3.5, 1.0, -1.0],
        ],
        dtype=torch.float32,
    )
    cat = torch.tensor([[0], [1], [0], [1], [0], [1]])
    x = TableTensor(
        columns={
            Stype.numerical: ("n0", "n1", "n2"),
            Stype.categorical: ("c0",),
        },
        numerical=numerical,
        categorical=CategoricalTensor.from_tensor(cat),
    )
    x_ctx, x_qry = x.split([4, 2], dim=0)
    y_cls = TableTensor(
        columns={Stype.categorical: ("target",)},
        categorical=CategoricalTensor(
            code=torch.tensor([[0], [1], [2], [1]]),
            categories=(torch.tensor([10, 20, 30]),),
        ),
    )
    y_reg = TableTensor.from_tensor(
        torch.tensor([[1.2], [2.4], [3.6], [4.8]], dtype=torch.float32)
    )
    return x_ctx, x_qry, y_cls, y_reg


def test_build_parser_defaults_and_flags() -> None:
    parser = build_parser()
    args = parser.parse_args([])

    assert args.task == Task.classification
    assert args.size == "small"
    assert args.init_checkpoint is None
    assert args.resume is None
    assert args.checkpoint_dir == Path("/data/KumoMoE/checkpoints/moe")
    assert args.output == Path("/data/KumoMoE/models/ckpt-kumo-small-moe.pt")
    assert args.moe_layers == "8,9,10,11"
    assert parse_moe_layers(args.moe_layers) == DEFAULT_MOE_LAYERS
    assert args.num_routed_experts == 8
    assert args.top_k == 2
    assert args.routed_init_scale == 0.5
    assert args.noise_std == 0.01
    assert args.train_scope == "moe_only"
    assert args.lr == 4e-5
    assert args.router_lr_mult == 5.0
    assert args.bias_update_rate == 1e-3
    assert args.bias_freeze_proportion == 0.8
    assert args.max_steps == 20_000
    assert args.min_rows == 400
    assert args.max_rows == 10_240
    assert args.max_columns_ladder == MAX_COLUMNS_LADDER
    assert args.min_train_size == 0.3
    assert args.max_train_size == 0.9
    assert args.replay_small is True
    assert args.global_batch_size == 64
    assert args.group_size == 4
    assert args.mem_preserve_threshold == 2048
    assert args.warmup_proportion == 0.05
    assert args.lr_end_factor == 0.01
    assert args.grad_clip == 1.0
    assert args.precision == "auto"
    assert args.log_interval == 50
    assert args.save_interval == 1000
    assert args.compile is False
    assert args.seed == 0
    assert args.attention_backend == "torch"
    assert args.workers == 0
    assert args.prefetch == 2

    assert args.keep_trivial_prob == 0.5
    assert args.correlated_block_prob == 0.3
    assert args.relabel_prob == 0.1
    assert args.coarsen_prob == 0.1
    assert args.high_cardinality_prob == 0.05
    assert args.y_heavy_tail_prob == 0.2
    assert args.structured_missingness_prob == 0.2
    assert args.mcar_missingness_prob == 0.01
    assert args.near_empty_missingness_prob == 0.05
    assert args.latent_driver_missingness_prob == 0.03
    assert args.softmax_argmax_prob == 0.15
    assert args.min_regression_train_std == 0.1

    disabled = parser.parse_args(["--no-replay-small"])
    assert disabled.replay_small is False

    with pytest.raises(SystemExit):
        parser.parse_args(["--init-checkpoint", "a.pt", "--resume", "b.pt"])

    assert parse_moe_layers(" 11, 8, 9, 8 ") == (8, 9, 11)
    with pytest.raises(ValueError, match="at least one layer"):
        parse_moe_layers(" , ")


def test_resolve_precision(monkeypatch: pytest.MonkeyPatch) -> None:
    cpu = torch.device("cpu")
    cuda = torch.device("cuda", 0)

    assert resolve_precision("auto", cpu) == "fp32"
    assert resolve_precision("fp32", cpu) == "fp32"
    assert resolve_precision("fp16", cpu) == "fp16"
    assert resolve_precision("bf16", cpu) == "bf16"

    monkeypatch.setattr(
        torch.cuda,
        "get_device_capability",
        lambda _dev: (7, 5),
    )
    assert resolve_precision("auto", cuda) == "fp16"
    assert resolve_precision("bf16", cuda) == "bf16"
    assert resolve_precision("fp32", cuda) == "fp32"

    monkeypatch.setattr(
        torch.cuda,
        "get_device_capability",
        lambda _dev: (8, 0),
    )
    assert resolve_precision("auto", cuda) == "bf16"
    assert resolve_precision("fp16", cuda) == "fp16"

    monkeypatch.setattr(
        torch.cuda,
        "get_device_capability",
        lambda _dev: (9, 0),
    )
    assert resolve_precision("auto", cuda) == "bf16"

    with pytest.raises(ValueError, match="Unsupported precision"):
        resolve_precision("fp8", cpu)


def test_bias_rate_at_step() -> None:
    kwargs = {
        "max_steps": 20_000,
        "base_rate": 1e-3,
        "freeze_proportion": 0.8,
    }
    assert bias_rate_at_step(0, **kwargs) == 1e-3
    assert bias_rate_at_step(15_999, **kwargs) == 1e-3
    assert bias_rate_at_step(16_000, **kwargs) == 0.0
    assert bias_rate_at_step(19_999, **kwargs) == 0.0
    assert bias_rate_at_step(20_000, **kwargs) == 0.0
    assert bias_rate_at_step(-1, **kwargs) == 0.0

    # Non-exact floor boundary: floor(0.8 * 7) == 5.
    assert (
        bias_rate_at_step(
            4,
            max_steps=7,
            base_rate=2e-3,
            freeze_proportion=0.8,
        )
        == 2e-3
    )
    assert (
        bias_rate_at_step(
            5,
            max_steps=7,
            base_rate=2e-3,
            freeze_proportion=0.8,
        )
        == 0.0
    )
    assert (
        bias_rate_at_step(
            0,
            max_steps=10,
            base_rate=1e-3,
            freeze_proportion=0.0,
        )
        == 0.0
    )
    assert (
        bias_rate_at_step(
            9,
            max_steps=10,
            base_rate=1e-3,
            freeze_proportion=1.0,
        )
        == 1e-3
    )


@withCUDA
def test_step_router_biases_and_format_diagnostics(
    device: torch.device,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _make_compact_moe(device=device)
    x = torch.randn(2, 12, 4, device=device)
    y = torch.tensor([[0, 1, 2, 1, 0, 2], [1, 0, 2, 0, 1, 2]], device=device)
    categorical_mask = torch.tensor(
        [[False, False, True, False], [False, True, False, False]],
        device=device,
    )

    for _, moe in model.iter_moe_modules():
        moe.router.reset_step_load()
    _ = model.forward_train(x=x, y=y, categorical_mask=categorical_mask)

    # Override _step_load with deterministic asymmetric counts to check exact
    # sign-step updates and DDP all_reduce behavior.
    moe_list = [moe for _, moe in model.iter_moe_modules()]
    moe_list[0].router._step_load.copy_(
        torch.tensor([40, 0, 0, 0], device=device, dtype=torch.int64)
    )
    moe_list[1].router._step_load.copy_(
        torch.tensor([10, 10, 10, 10], device=device, dtype=torch.int64)
    )

    loads = step_router_biases(model, rate=1e-3, world_size=1)
    assert loads.shape == (2, 4)
    assert torch.equal(
        loads[0],
        torch.tensor([40, 0, 0, 0], device=device, dtype=torch.int64),
    )

    # Mean count is 10: expert 0 has sign(10 - 40) = -1, others +1;
    # after mean-centering [-1, 1, 1, 1] - 0.5 = [-1.5, 0.5, 0.5, 0.5].
    expected_bias_0 = torch.tensor(
        [-1.5e-3, 0.5e-3, 0.5e-3, 0.5e-3],
        device=device,
        dtype=torch.float32,
    )
    torch.testing.assert_close(
        moe_list[0].router.expert_bias,
        expected_bias_0,
        rtol=1e-6,
        atol=1e-7,
    )
    torch.testing.assert_close(
        moe_list[1].router.expert_bias,
        torch.zeros(4, device=device, dtype=torch.float32),
        rtol=0,
        atol=1e-7,
    )

    # Rate 0.0 (cooldown) leaves biases unchanged.
    bias_snapshot = moe_list[0].router.expert_bias.clone()
    _ = step_router_biases(model, rate=0.0, world_size=1)
    assert torch.equal(moe_list[0].router.expert_bias, bias_snapshot)

    # Verify DDP reduction path sums peer loads before updating bias.
    moe_list[1].router._step_load.copy_(
        torch.tensor([20, 0, 0, 0], device=device, dtype=torch.int64)
    )
    peer_loads = torch.tensor(
        [[0, 40, 0, 0], [0, 0, 0, 0]],
        device=device,
        dtype=torch.int64,
    )

    def fake_all_reduce(tensor: Tensor, op: Any = None) -> None:
        assert op == dist.ReduceOp.SUM
        tensor.add_(peer_loads)

    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "all_reduce", fake_all_reduce)
    reduced = step_router_biases(model, rate=1e-3, world_size=2)
    assert torch.equal(
        reduced[0],
        torch.tensor([40, 40, 0, 0], device=device, dtype=torch.int64),
    )
    torch.testing.assert_close(
        moe_list[1].router.expert_bias,
        expected_bias_0,
        rtol=1e-6,
        atol=1e-7,
    )

    diag = format_router_diagnostics(model, global_loads=reduced)
    lines = diag.splitlines()
    assert len(lines) == 2
    assert "L02:" in lines[0]
    assert "active=2/4" in lines[0]
    assert "max/mean=2.00" in lines[0]
    assert "entropy=" in lines[0]
    assert "bias=[" in lines[0]
    assert "routed/shared_rms=" in lines[0]
    assert "L03:" in lines[1]
    assert "active=1/4" in lines[1]

    local_diag = format_router_diagnostics(model)
    assert len(local_diag.splitlines()) == 2

    with pytest.raises(ValueError, match="global_loads"):
        format_router_diagnostics(
            model,
            global_loads=torch.zeros((1, 4), device=device),
        )


def test_legacy_onehot_and_moe_init_checkpoint_loading(
    tmp_path: Path,
) -> None:
    onehot_ckpt = tmp_path / "dense_onehot.pt"
    dense_onehot = _save_synthetic_small_dense_checkpoint(
        onehot_ckpt,
        task=Task.classification,
        use_onehot_y_emb=True,
    )
    dense_onehot.eval()

    loaded_zero_noise = _init_moe_model(
        task=Task.classification,
        size="small",
        moe_layers=DEFAULT_MOE_LAYERS,
        num_routed_experts=8,
        top_k=2,
        routed_init_scale=0.5,
        noise_std=0.0,
        seed=123,
        attention_backend="torch",
        device=torch.device("cpu"),
        init_checkpoint=onehot_ckpt,
    )
    loaded_zero_noise.eval()

    assert isinstance(loaded_zero_noise.row_embedding.y_emb, Embedding)
    assert isinstance(loaded_zero_noise.icl_block.y_emb, Embedding)

    x = torch.randn(2, 10, 5)
    y = torch.tensor([[0, 3, 1, 2, 0, 1], [2, 1, 0, 3, 2, 1]])
    categorical_mask = torch.tensor(
        [
            [False, True, False, False, True],
            [True, False, False, True, False],
        ]
    )
    with torch.no_grad():
        expected = dense_onehot.forward_train(
            x=x,
            y=y,
            categorical_mask=categorical_mask,
        )
        actual = loaded_zero_noise.forward_train(
            x=x,
            y=y,
            categorical_mask=categorical_mask,
        )
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)

    # Deterministic CPU-seeded upcycling across independent runs even if
    # global RNG state differs.
    torch.manual_seed(1)
    moe_a = _init_moe_model(
        task=Task.classification,
        size="small",
        moe_layers=DEFAULT_MOE_LAYERS,
        num_routed_experts=8,
        top_k=2,
        routed_init_scale=0.5,
        noise_std=0.01,
        seed=99,
        attention_backend="torch",
        device=torch.device("cpu"),
        init_checkpoint=onehot_ckpt,
    )
    torch.manual_seed(9999)
    moe_b = _init_moe_model(
        task=Task.classification,
        size="small",
        moe_layers=DEFAULT_MOE_LAYERS,
        num_routed_experts=8,
        top_k=2,
        routed_init_scale=0.5,
        noise_std=0.01,
        seed=99,
        attention_backend="torch",
        device=torch.device("cpu"),
        init_checkpoint=onehot_ckpt,
    )
    for (name_a, param_a), (name_b, param_b) in zip(
        moe_a.named_parameters(),
        moe_b.named_parameters(),
        strict=True,
    ):
        assert name_a == name_b
        assert torch.equal(param_a, param_b)

    # Existing MoE checkpoint passed to --init-checkpoint preserves weights
    # and persistent expert_bias directly without re-perturbing weights.
    for _, moe in moe_a.iter_moe_modules():
        moe.router.expert_bias.copy_(
            torch.linspace(-0.0035, 0.0035, 8, dtype=torch.float32)
        )
    moe_ckpt = tmp_path / "existing_moe.pt"
    save_checkpoint(
        moe_ckpt,
        {
            "model": moe_a.state_dict(),
            "task": "classification",
            "size": "small",
            "precision": "fp32",
            "moe_config": {
                "moe_layers": DEFAULT_MOE_LAYERS,
                "num_routed_experts": 8,
                "top_k": 2,
            },
        },
    )
    reloaded_moe = _init_moe_model(
        task=Task.classification,
        size="small",
        moe_layers=DEFAULT_MOE_LAYERS,
        num_routed_experts=8,
        top_k=2,
        routed_init_scale=0.5,
        noise_std=0.05,
        seed=777,
        attention_backend="torch",
        device=torch.device("cpu"),
        init_checkpoint=moe_ckpt,
    )
    for key, tensor in moe_a.state_dict().items():
        assert torch.equal(reloaded_moe.state_dict()[key], tensor)

    with pytest.raises(ValueError, match="Checkpoint task"):
        _init_moe_model(
            task=Task.regression,
            size="small",
            moe_layers=DEFAULT_MOE_LAYERS,
            num_routed_experts=8,
            top_k=2,
            routed_init_scale=0.5,
            noise_std=0.01,
            seed=0,
            attention_backend="torch",
            device=torch.device("cpu"),
            init_checkpoint=moe_ckpt,
        )


def test_skipped_nonfinite_step_preserves_bias_and_resets_load(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    init_ckpt = tmp_path / "init_cls.pt"
    _save_synthetic_small_dense_checkpoint(
        init_ckpt,
        task=Task.classification,
    )
    ckpt_dir = tmp_path / "ckpts_skip"
    out_ckpt = tmp_path / "out_skip.pt"

    captured_models: list[_KumoTabularMoE] = []
    real_init = train_moe._init_moe_model

    def spy_init(**kwargs: Any) -> _KumoTabularMoE:
        model = real_init(**kwargs)
        captured_models.append(model)
        return model

    monkeypatch.setattr(train_moe, "_init_moe_model", spy_init)

    real_clip = torch.nn.utils.clip_grad_norm_
    clip_calls = 0
    call1_total_loads: list[int] = []

    def spy_clip(
        parameters: Any, max_norm: float, *args: Any, **kw: Any
    ) -> Tensor:
        nonlocal clip_calls
        clip_calls += 1
        model = captured_models[0]
        if clip_calls == 1:
            for _, moe in model.iter_moe_modules():
                total = int(moe.router._step_load.sum().item())
                assert total > 0
                call1_total_loads.append(total)
                assert not moe.router.expert_bias.any()
            return torch.tensor(float("nan"))

        # Second attempt at step 0: previous skipped step must NOT have updated
        # expert_bias, and start-of-step reset_step_load() must have cleared
        # call 1's counts so call 2 only reflects a single batch's tokens.
        for idx, (_, moe) in enumerate(model.iter_moe_modules()):
            assert not moe.router.expert_bias.any()
            total = int(moe.router._step_load.sum().item())
            assert total > 0
            # Layers 8..10 always route global_batch_size * num_rows * top_k
            # tokens (2 * 64 * 2 == 256); without reset_step_load() it would
            # have doubled to 512.
            if idx < 3:
                assert total == call1_total_loads[idx]
        return real_clip(parameters, max_norm, *args, **kw)

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", spy_clip)

    main(
        [
            "--task",
            "classification",
            "--size",
            "small",
            "--init-checkpoint",
            str(init_ckpt),
            "--checkpoint-dir",
            str(ckpt_dir),
            "--output",
            str(out_ckpt),
            "--max-steps",
            "1",
            "--bias-freeze-proportion",
            "1.0",
            "--save-interval",
            "1",
            "--log-interval",
            "1",
            "--min-rows",
            "64",
            "--max-rows",
            "64",
            "--min-train-size",
            "0.45",
            "--max-train-size",
            "0.55",
            "--max-columns-ladder",
            "[[null, 12]]",
            "--global-batch-size",
            "2",
            "--group-size",
            "2",
            "--seed",
            "3",
        ]
    )

    assert clip_calls == 2
    trained_model = captured_models[0]
    for idx, layer in enumerate(trained_model.icl_block.layers):
        is_wrapped = isinstance(layer.forward, functools.partial)
        if idx in DEFAULT_MOE_LAYERS:
            assert is_wrapped
        else:
            assert not is_wrapped
    for row_block in trained_model.row_embedding.row_blocks:
        assert not isinstance(row_block.forward, functools.partial)

    recovery = torch.load(
        ckpt_dir / "step-000000000001.pt",
        map_location="cpu",
        weights_only=True,
    )
    assert recovery["step"] == 1
    assert recovery["skipped_steps"] == 1

    final_payload = torch.load(out_ckpt, map_location="cpu", weights_only=True)
    any_bias_updated = any(
        final_payload["model"][
            f"icl_block.layers.{layer_idx}.mlp.router.expert_bias"
        ].any()
        for layer_idx in DEFAULT_MOE_LAYERS
    )
    assert any_bias_updated


def test_main_end_to_end_classification_resume_and_from_checkpoint(
    tmp_path: Path,
) -> None:
    init_cls = tmp_path / "init_cls_onehot.pt"
    dense_cls = _save_synthetic_small_dense_checkpoint(
        init_cls,
        task=Task.classification,
        use_onehot_y_emb=True,
    )
    frozen_readout_before = (
        dense_cls.row_embedding.readout_token.detach().clone()
    )
    frozen_layer0_before = (
        dense_cls.state_dict()["icl_block.layers.0.mlp.1.weight"]
        .detach()
        .clone()
    )

    ckpt_dir = tmp_path / "ckpts_cls"
    out_step1 = tmp_path / "cls_step1.pt"
    common_flags = [
        "--task",
        "classification",
        "--size",
        "small",
        "--checkpoint-dir",
        str(ckpt_dir),
        "--min-rows",
        "64",
        "--max-rows",
        "64",
        "--min-train-size",
        "0.45",
        "--max-train-size",
        "0.55",
        "--max-columns-ladder",
        "[[null, 12]]",
        "--global-batch-size",
        "2",
        "--group-size",
        "2",
        "--mem-preserve-threshold",
        "32",
        "--save-interval",
        "1",
        "--log-interval",
        "1",
        "--seed",
        "5",
    ]

    main(
        [
            *common_flags,
            "--init-checkpoint",
            str(init_cls),
            "--output",
            str(out_step1),
            "--max-steps",
            "1",
        ]
    )

    step1_ckpt = ckpt_dir / "step-000000000001.pt"
    assert step1_ckpt.is_file()

    # Refuses to clobber existing recovery directory without --resume.
    with pytest.raises(FileExistsError, match="already contains recovery"):
        main(
            [
                *common_flags,
                "--init-checkpoint",
                str(init_cls),
                "--output",
                str(out_step1),
                "--max-steps",
                "2",
            ]
        )

    for tag in ("a", "b", "c", "d"):
        (ckpt_dir / f"step-000000000000-{tag}.pt").write_bytes(b"old")

    out_cls = tmp_path / "cls_final.pt"
    main(
        [
            *common_flags,
            "--resume",
            str(step1_ckpt),
            "--output",
            str(out_cls),
            "--max-steps",
            "2",
        ]
    )

    step2_ckpt = ckpt_dir / "step-000000000002.pt"
    assert step2_ckpt.is_file()
    retained = sorted(p.name for p in ckpt_dir.glob("step-*.pt"))
    assert len(retained) == 5
    assert "step-000000000000-a.pt" not in retained
    assert "step-000000000001.pt" in retained
    assert "step-000000000002.pt" in retained
    assert out_cls.is_file()

    saved_cls = torch.load(out_cls, map_location="cpu", weights_only=True)
    assert set(saved_cls.keys()) == {
        "model",
        "task",
        "size",
        "precision",
        "moe_config",
    }
    assert saved_cls["task"] == "classification"
    assert saved_cls["size"] == "small"
    assert saved_cls["precision"] in {"fp32", "fp16", "bf16"}
    assert saved_cls["moe_config"] == {
        "moe_layers": DEFAULT_MOE_LAYERS,
        "num_routed_experts": 8,
        "top_k": 2,
    }
    assert torch.equal(
        saved_cls["model"]["row_embedding.readout_token"],
        frozen_readout_before,
    )
    assert torch.equal(
        saved_cls["model"]["icl_block.layers.0.mlp.1.weight"],
        frozen_layer0_before,
    )

    x_ctx, x_qry, y_cls, _ = _eval_tables()
    moe_cls = KumoTabularMoE.from_checkpoint(out_cls, device="cpu")
    moe_cls.fit(x_ctx, y_cls)
    cls_preds = moe_cls.predict(x_qry)
    assert cls_preds.numerical.shape == (2, 3)
    assert cls_preds.numerical.isfinite().all()
    torch.testing.assert_close(
        cls_preds.numerical.sum(dim=-1),
        torch.ones(2),
        rtol=1e-4,
        atol=1e-4,
    )


def test_main_end_to_end_regression_and_compile_auto_no_replay(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    init_reg = tmp_path / "init_reg.pt"
    _save_synthetic_small_dense_checkpoint(
        init_reg,
        task=Task.regression,
    )

    # Variable sequence length with --compile must raise ValueError.
    with pytest.raises(ValueError, match="fixed sequence length"):
        main(
            [
                "--task",
                "regression",
                "--init-checkpoint",
                str(init_reg),
                "--checkpoint-dir",
                str(tmp_path / "ckpts_bad_compile"),
                "--output",
                str(tmp_path / "bad.pt"),
                "--min-rows",
                "48",
                "--max-rows",
                "64",
                "--global-batch-size",
                "2",
                "--group-size",
                "2",
                "--compile",
            ]
        )

    # Fixed sequence length (--min-rows 64 --max-rows 64 --compile) without
    # passing --no-replay-small auto-disables replay_small and runs compiled
    # padded forward_train + regression quantile loss cleanly.
    compile_calls: list[dict[str, Any]] = []

    def fast_eager_compile(self: _KumoTabularMoE, **kwargs: Any) -> Any:
        compile_calls.append(kwargs)
        return torch.nn.Module.compile(self, backend="eager", **kwargs)

    monkeypatch.setattr(_KumoTabularMoE, "compile", fast_eager_compile)

    ckpt_dir = tmp_path / "ckpts_reg"
    out_reg = tmp_path / "reg_final.pt"
    main(
        [
            "--task",
            "regression",
            "--size",
            "small",
            "--init-checkpoint",
            str(init_reg),
            "--checkpoint-dir",
            str(ckpt_dir),
            "--output",
            str(out_reg),
            "--train-scope",
            "moe_and_upper",
            "--max-steps",
            "2",
            "--save-interval",
            "2",
            "--log-interval",
            "1",
            "--min-rows",
            "64",
            "--max-rows",
            "64",
            "--min-train-size",
            "0.45",
            "--max-train-size",
            "0.55",
            "--max-columns-ladder",
            "[[null, 12]]",
            "--global-batch-size",
            "2",
            "--group-size",
            "2",
            "--compile",
            "--seed",
            "11",
        ]
    )

    assert compile_calls == [{"fullgraph": True, "dynamic": False}]
    assert out_reg.is_file()

    saved_reg = torch.load(out_reg, map_location="cpu", weights_only=True)
    assert saved_reg["task"] == "regression"
    assert saved_reg["size"] == "small"
    assert saved_reg["moe_config"] == {
        "moe_layers": DEFAULT_MOE_LAYERS,
        "num_routed_experts": 8,
        "top_k": 2,
    }

    x_ctx, x_qry, _, y_reg = _eval_tables()
    moe_reg = KumoTabularMoE.from_checkpoint(out_reg, device="cpu")
    moe_reg.fit(x_ctx, y_reg)
    reg_preds = moe_reg.predict(x_qry)
    assert reg_preds.numerical.shape == (2, 999)
    assert reg_preds.numerical.isfinite().all()


def test_multiworker_clean_exit_without_abort(tmp_path: Path) -> None:
    dense_ckpt = tmp_path / "dense_cls.pt"
    _save_synthetic_small_dense_checkpoint(
        dense_ckpt,
        task=Task.classification,
    )
    repo_root = Path(__file__).resolve().parents[4]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo_root)
    env["OMP_NUM_THREADS"] = "1"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "train.kumo.tabular.train_moe",
            "--task",
            "classification",
            "--size",
            "small",
            "--init-checkpoint",
            str(dense_ckpt),
            "--checkpoint-dir",
            str(tmp_path / "ckpts"),
            "--output",
            str(tmp_path / "out.pt"),
            "--max-steps",
            "2",
            "--save-interval",
            "10",
            "--log-interval",
            "1",
            "--min-rows",
            "64",
            "--max-rows",
            "64",
            "--max-columns-ladder",
            "[[null, 12]]",
            "--global-batch-size",
            "2",
            "--group-size",
            "2",
            "--workers",
            "2",
            "--precision",
            "fp32",
        ],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "terminate called" not in result.stderr
    assert "Exception ignored" not in result.stderr
    assert "Aborted" not in result.stderr
    assert (tmp_path / "out.pt").is_file()
