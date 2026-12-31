# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import warnings
from pathlib import Path
from typing import Any, Literal, cast

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor
from torch._dynamo.testing import CompileCounter
from torch.nn import Embedding, Linear

import sdm.processing as sp
from sdm import CategoricalTensor, Stype, TableTensor, Task
from sdm.cache import Cache
from sdm.models import KumoTabular
from sdm.models.kumo.tabular.block import KumoTabularTransformerBlock
from sdm.models.kumo.tabular.model import _KumoTabular
from sdm.models.kumo.tabular.moe import (
    DEFAULT_MOE_LAYERS,
    KumoTabularMoE,
    KumoTabularMoEBlock,
    _KumoTabularMoE,
    _MoEICLBlock,
    upcycle_kumo_network,
)
from sdm.nn import LogScale, MoEMLP
from sdm.testing import onlyCUDA, withCUDA


class _OneHotLinear(Linear):
    def forward(self, input: Tensor) -> Tensor:  # noqa: A002
        encoded = F.one_hot(input, num_classes=self.in_features)
        return super().forward(encoded.to(self.weight.dtype))


def _randomize_zero_params(module: torch.nn.Module, std: float = 0.02) -> None:
    with torch.no_grad():
        for param in module.parameters():
            if not param.any():
                torch.nn.init.normal_(param, std=std)


def _make_compact_dense_network(
    *,
    num_classes: int = 4,
    num_quantiles: int = 7,
    num_icl_layers: int = 4,
    kv_heads: int | None = None,
    device: torch.device,
) -> _KumoTabular:
    net = _KumoTabular(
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
        num_icl_layers=num_icl_layers,
        num_icl_heads=4,
        num_icl_key_value_heads_for_query=kv_heads,
        device=device,
    )
    _randomize_zero_params(net, std=0.05)
    return net


def _features(
    stype: Stype = Stype.categorical,
    *,
    device: torch.device,
) -> tuple[TableTensor, ...]:
    numerical = torch.tensor(
        [
            [100.0, 200.0],
            [101.0, 201.0],
            [102.0, 202.0],
            [103.0, 203.0],
            [104.0, 204.0],
        ],
        device=device,
    )
    label = torch.tensor([[0], [1], [0], [0], [1]], device=device)
    if stype == Stype.categorical:
        x = TableTensor(
            columns={Stype.numerical: ("n0", "n1"), Stype.categorical: ("c",)},
            numerical=numerical,
            categorical=CategoricalTensor.from_tensor(label),
        )
    else:
        x = TableTensor(
            columns={Stype.numerical: ("n0", "n1", "c")},
            numerical=torch.cat((numerical, label.float()), dim=-1),
        )
    return x.split(3, dim=0)


def _cls_target(
    num_classes: int = 3,
    *,
    device: torch.device,
) -> TableTensor:
    return TableTensor(
        columns={Stype.categorical: ("target",)},
        categorical=CategoricalTensor(
            code=torch.tensor(
                [[0], [num_classes - 1], [0]],
                device=device,
            ),
            categories=(torch.arange(num_classes, device=device).mul(10),),
        ),
    )


def _reg_target(*, device: torch.device) -> TableTensor:
    values = torch.tensor([[10.0], [20.0], [30.0]], device=device)
    return TableTensor.from_tensor(values)


def _recipe() -> sp.Recipe:
    return sp.Recipe(
        features=[sp.ToNumerical()],
        target=sp.StypeDispatch(numerical=sp.Standardize()),
        output=[sp.AverageEstimators()],
    )


def test_moe_layers_and_constructor_validation(tmp_path: Path) -> None:
    assert DEFAULT_MOE_LAYERS == (8, 9, 10, 11)

    model = KumoTabularMoE(
        task="classification",
        size="small",
        moe_layers=[11, 8, 9, 8],
        num_routed_experts=4,
        top_k=2,
        pretrained=False,
    )
    assert model.moe_layers == (8, 9, 11)

    with pytest.raises(ValueError, match="must not be empty"):
        KumoTabularMoE(
            task="classification",
            size="small",
            moe_layers=(),
            pretrained=False,
        )

    with pytest.raises(ValueError, match="out of range"):
        KumoTabularMoE(
            task="classification",
            size="small",
            moe_layers=(-1, 8),
            pretrained=False,
        )

    with pytest.raises(ValueError, match="out of range"):
        KumoTabularMoE(
            task="classification",
            size="small",
            moe_layers=(8, 12),
            pretrained=False,
        )

    dummy_ckpt = tmp_path / "dummy.pt"
    with pytest.raises(ValueError, match="Cannot specify both"):
        KumoTabularMoE(
            task="classification",
            checkpoint=dummy_ckpt,
            pretrained=True,
        )

    dense_net = _make_compact_dense_network(device=torch.device("cpu"))
    moe_net = upcycle_kumo_network(
        dense_net,
        moe_layers=(2, 3),
        num_routed_experts=4,
        top_k=2,
    )
    with pytest.raises(TypeError, match="dense '_KumoTabular'"):
        upcycle_kumo_network(moe_net, moe_layers=(2, 3))


@withCUDA
def test_moe_block_zero_init_peak_bytes_and_chunked_masking(
    device: torch.device,
) -> None:
    moe_block = KumoTabularMoEBlock(
        channels=16,
        num_heads=4,
        query_scaling=LogScale(num_heads=4, device=device),
        num_routed_experts=4,
        top_k=2,
        device=device,
    )
    dense_block = KumoTabularTransformerBlock(
        channels=16,
        num_heads=4,
        query_scaling=LogScale(num_heads=4, device=device),
        device=device,
    )
    assert isinstance(moe_block.mlp, MoEMLP)

    moe_bytes = moe_block.peak_bytes_per_example(
        element_size=2,
        query_length=10,
    )
    dense_bytes = dense_block.peak_bytes_per_example(
        element_size=2,
        query_length=10,
    )
    assert moe_bytes > dense_bytes

    query = torch.randn(2, 3, 5, 16, device=device)
    key_value = torch.randn(2, 3, 4, 16, device=device)
    torch.testing.assert_close(
        moe_block(query=query, key_value=key_value),
        query,
        rtol=0,
        atol=0,
    )

    _randomize_zero_params(moe_block, std=0.05)

    # Verify batch_size_limit chunking matches unchunked execution in eval.
    moe_block.eval()
    with torch.no_grad():
        unchunked = moe_block(query=query, key_value=key_value)
        chunked = moe_block(
            query=query,
            key_value=key_value,
            batch_size_limit=2,
        )
    torch.testing.assert_close(chunked, unchunked, rtol=1e-5, atol=1e-5)

    # Verify token_mask threads into MoEMLP.router._step_load during training.
    moe_block.train()
    moe_block.mlp.router.reset_step_load()
    token_mask = torch.zeros(2, 3, 5, dtype=torch.bool, device=device)
    token_mask[:, :, 2:] = True  # 2 * 3 * 3 = 18 valid tokens
    out = moe_block(
        query=query,
        key_value=key_value,
        token_mask=token_mask,
    )
    assert out.shape == query.shape
    assert int(moe_block.mlp.router._step_load.sum().item()) == 18 * 2


@withCUDA
def test_upcycle_zero_noise_dense_parity_and_pretrained_helpers(
    device: torch.device,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dense_model = KumoTabular(
        task=("classification", "regression"),
        size="small",
        pretrained=False,
        device=device,
    )
    _randomize_zero_params(dense_model, std=0.02)
    dense_model.eval()

    def _fake_load_from_pretrained(
        self: KumoTabular,
        size: Literal["small", "medium", "large"],
        device: torch.device | str | None,
    ) -> KumoTabular:
        del size
        target = (
            torch.get_default_device()
            if device is None
            else torch.device(device)
        )
        for task_key, net in self.models.items():
            ref_state = {
                k: v.detach().clone().to(target)
                for k, v in dense_model.models[task_key].state_dict().items()
            }
            net.load_state_dict(ref_state, assign=True)
        return self

    monkeypatch.setattr(
        KumoTabular,
        "_load_from_pretrained",
        _fake_load_from_pretrained,
    )

    moe_zero = KumoTabularMoE(
        task=("classification", "regression"),
        size="small",
        moe_layers=(8, 9, 10, 11),
        num_routed_experts=8,
        top_k=2,
        pretrained=True,
        device=device,
    )

    # Classification <= 10 classes.
    x_ctx, x_qry = _features(Stype.categorical, device=device)
    y_cls_3 = _cls_target(3, device=device)
    expected_cls_3 = dense_model(x_ctx, y_cls_3, x_qry, recipe=_recipe())
    actual_cls_3 = moe_zero(x_ctx, y_cls_3, x_qry, recipe=_recipe())
    assert actual_cls_3.columns == expected_cls_3.columns
    torch.testing.assert_close(
        actual_cls_3.numerical,
        expected_cls_3.numerical,
        rtol=1e-4,
        atol=1e-4,
    )

    # Classification > 10 classes via ECOC.
    x_ecoc = TableTensor.from_tensor(torch.randn(20, 4, device=device))
    x_ecoc_ctx, x_ecoc_qry = x_ecoc.split(16, dim=0)
    y_ecoc = TableTensor(
        columns={Stype.categorical: ("target",)},
        categorical=CategoricalTensor(
            code=torch.arange(16, device=device).remainder(12).unsqueeze(-1),
            categories=(torch.arange(12, device=device),),
        ),
    )
    expected_ecoc = dense_model(
        x_ecoc_ctx,
        y_ecoc,
        x_ecoc_qry,
        num_estimators=3,
        estimator_batch_size=2,
        generator=torch.Generator(device=device).manual_seed(7),
    )
    actual_ecoc = moe_zero(
        x_ecoc_ctx,
        y_ecoc,
        x_ecoc_qry,
        num_estimators=3,
        estimator_batch_size=2,
        generator=torch.Generator(device=device).manual_seed(7),
    )
    assert actual_ecoc.columns == expected_ecoc.columns
    torch.testing.assert_close(
        actual_ecoc.numerical,
        expected_ecoc.numerical,
        rtol=1e-4,
        atol=1e-4,
    )

    # Regression (999 quantiles).
    x_reg_ctx, x_reg_qry = _features(Stype.numerical, device=device)
    y_reg = _reg_target(device=device)
    expected_reg = dense_model(x_reg_ctx, y_reg, x_reg_qry, recipe=_recipe())
    actual_reg = moe_zero(x_reg_ctx, y_reg, x_reg_qry, recipe=_recipe())
    assert actual_reg.columns == expected_reg.columns
    torch.testing.assert_close(
        actual_reg.numerical,
        expected_reg.numerical,
        rtol=1e-4,
        atol=1e-4,
    )

    # Deterministic noisy upcycling via from_pretrained_upcycle.
    up1 = KumoTabularMoE.from_pretrained_upcycle(
        task="classification",
        size="small",
        moe_layers=(8, 11),
        num_routed_experts=4,
        top_k=2,
        noise_std=0.01,
        generator=torch.Generator(device="cpu").manual_seed(42),
        device=device,
    )
    up2 = KumoTabularMoE.from_pretrained_upcycle(
        task="classification",
        size="small",
        moe_layers=(8, 11),
        num_routed_experts=4,
        top_k=2,
        noise_std=0.01,
        generator=torch.Generator(device="cpu").manual_seed(42),
        device=device,
    )
    net1 = cast(_KumoTabularMoE, up1.models[Task.classification])
    net2 = cast(_KumoTabularMoE, up2.models[Task.classification])
    for p1, p2 in zip(net1.parameters(), net2.parameters(), strict=True):
        assert torch.equal(p1, p2)

    moe_list = list(net1.iter_moe_modules())
    assert [idx for idx, _ in moe_list] == [8, 11]
    _, first_moe = moe_list[0]
    assert not torch.allclose(first_moe.w1[0], first_moe.w1[1])


@withCUDA
def test_one_shot_forward_vs_fit_predict_cache_parity(
    device: torch.device,
) -> None:
    model = KumoTabularMoE(
        task=("classification", "regression"),
        size="small",
        moe_layers=(8, 9, 10, 11),
        num_routed_experts=4,
        top_k=2,
        pretrained=False,
        device=device,
    )
    _randomize_zero_params(model, std=0.02)
    with torch.no_grad():
        for task_net in model.models.values():
            moe_net = cast(_KumoTabularMoE, task_net)
            for idx, moe in moe_net.iter_moe_modules():
                moe.router.expert_bias.copy_(
                    torch.tensor(
                        [0.3, -0.1, 0.2, -0.4],
                        device=device,
                    )
                    * (idx - 7)
                )
    model.eval()

    x_ctx, x_qry = _features(Stype.categorical, device=device)
    for num_classes in (3, 11):
        target = _cls_target(num_classes, device=device)
        expected = model(
            x_context=x_ctx,
            y_context=target,
            x_query=x_qry,
            recipe=_recipe(),
            generator=torch.Generator(device=device).manual_seed(0),
        )
        model.fit(
            x=x_ctx,
            y=target,
            recipe=_recipe(),
            generator=torch.Generator(device=device).manual_seed(0),
        )
        actual = model.predict(x_qry)
        assert actual.size() == (2, num_classes)
        assert actual.columns == expected.columns
        torch.testing.assert_close(
            actual.numerical,
            expected.numerical,
            rtol=1e-4,
            atol=1e-4,
        )

    x_reg_ctx, x_reg_qry = _features(Stype.numerical, device=device)
    reg_target = _reg_target(device=device)
    expected_reg = model(x_reg_ctx, reg_target, x_reg_qry, recipe=_recipe())
    model.fit(x=x_reg_ctx, y=reg_target, recipe=_recipe())
    actual_reg = model.predict(x_reg_qry)
    torch.testing.assert_close(
        actual_reg.numerical,
        expected_reg.numerical,
        rtol=1e-4,
        atol=1e-4,
    )

    # Also test _MoEICLBlock cache recording/replay with MQA/GQA kv_heads=1.
    gqa_icl = _MoEICLBlock(
        num_classes=3,
        out_channels=4,
        channels=16,
        num_layers=3,
        num_heads=4,
        num_key_value_heads_for_query=1,
        moe_layers=(1, 2),
        num_routed_experts=4,
        top_k=2,
        device=device,
    )
    _randomize_zero_params(gqa_icl, std=0.05)
    gqa_icl.eval()
    x_icl = torch.randn(2, 6, 16, device=device)
    y_icl = torch.randint(3, (2, 4), device=device)
    with torch.no_grad():
        direct_out = gqa_icl(x_icl.clone(), y_icl)
        cache = Cache()
        fit_out = gqa_icl(x_icl[..., :4, :].clone(), y_icl, cache=cache)
        replay_out = gqa_icl(
            x_icl[..., 4:, :].clone(),
            y_icl[..., :0],
            cache=cache.freeze(),
        )
    assert fit_out.shape == (2, 0, 4)
    torch.testing.assert_close(replay_out, direct_out, rtol=1e-4, atol=1e-4)


@withCUDA
@pytest.mark.parametrize(
    "scope",
    ["moe_only", "moe_and_upper", "full"],
)
@pytest.mark.parametrize("kv_heads", [None, 1])
@pytest.mark.parametrize("use_train_size", [False, True])
def test_set_train_scope_frozen_prefix_gradient_parity(
    device: torch.device,
    scope: Literal["moe_only", "moe_and_upper", "full"],
    kv_heads: int | None,
    use_train_size: bool,
) -> None:
    dense_net = _make_compact_dense_network(
        num_classes=3,
        num_quantiles=0,
        num_icl_layers=4,
        kv_heads=kv_heads,
        device=device,
    )
    moe_net = upcycle_kumo_network(
        dense_net,
        moe_layers=(2, 3),
        num_routed_experts=4,
        top_k=2,
        noise_std=0.05,
        generator=torch.Generator(device="cpu").manual_seed(11),
    ).train()

    ref_net = copy.deepcopy(moe_net).train()
    moe_net.set_train_scope(scope)

    # Disable the no_grad prefix shortcut on ref_net while keeping all
    # parameters trainable so autograd computes full reference gradients.
    ref_net.set_train_scope("full")
    ref_net._row_prefix_frozen = False
    ref_net.icl_block._frozen_prefix_layers = 0

    assert not moe_net.row_embedding.rope.inv_freq.requires_grad
    if scope == "moe_only":
        assert moe_net._row_prefix_frozen
        assert moe_net.icl_block._frozen_prefix_layers == 2
        assert not any(
            p.requires_grad for p in moe_net.row_embedding.parameters()
        )
        assert not any(
            p.requires_grad for p in moe_net.icl_block.head.parameters()
        )
        for idx in (2, 3):
            block = cast(KumoTabularMoEBlock, moe_net.icl_block.layers[idx])
            assert not any(p.requires_grad for p in block.attn.parameters())
            assert all(p.requires_grad for p in block.mlp.parameters())
    elif scope == "moe_and_upper":
        assert moe_net._row_prefix_frozen
        assert moe_net.icl_block._frozen_prefix_layers == 2
        assert not any(
            p.requires_grad for p in moe_net.icl_block.layers[1].parameters()
        )
        assert all(
            p.requires_grad for p in moe_net.icl_block.layers[2].parameters()
        )
        assert all(
            p.requires_grad for p in moe_net.icl_block.head.parameters()
        )
    else:
        assert not moe_net._row_prefix_frozen
        assert moe_net.icl_block._frozen_prefix_layers == 0
        assert any(p.requires_grad for p in moe_net.row_embedding.parameters())

    x = torch.randn(2, 6, 4, device=device)
    cat_mask = torch.tensor(
        [[False, True, False, False], [True, False, False, False]],
        device=device,
    )
    x = x.where(~cat_mask[:, None], torch.randint_like(x, 2))
    num_columns = torch.tensor([3, 4], device=device)

    if use_train_size:
        y = torch.randint(3, (2, 5), device=device)
        train_size = torch.tensor([3, 4], dtype=torch.int32, device=device)
    else:
        y = torch.randint(3, (2, 4), device=device)
        train_size = None

    out_moe = moe_net.forward_train(
        x=x,
        y=y,
        categorical_mask=cat_mask,
        num_columns=num_columns,
        train_size=train_size,
    )
    out_ref = ref_net.forward_train(
        x=x,
        y=y,
        categorical_mask=cat_mask,
        num_columns=num_columns,
        train_size=train_size,
    )
    torch.testing.assert_close(out_moe, out_ref, rtol=1e-5, atol=1e-5)

    grad_out = torch.randn_like(out_moe)
    (out_moe * grad_out).sum().backward()
    (out_ref * grad_out).sum().backward()

    for (name, p_moe), (_, p_ref) in zip(
        moe_net.named_parameters(),
        ref_net.named_parameters(),
        strict=True,
    ):
        if not p_moe.requires_grad:
            assert p_moe.grad is None, name
            continue
        assert p_moe.grad is not None, name
        assert p_ref.grad is not None, name
        assert p_moe.grad.isfinite().all(), name
        torch.testing.assert_close(
            p_moe.grad,
            p_ref.grad,
            rtol=1e-5,
            atol=1e-5,
        )


@withCUDA
@pytest.mark.parametrize("kv_heads", [None, 1])
def test_last_layer_train_size_load_masking(
    device: torch.device,
    kv_heads: int | None,
) -> None:
    dense_net = _make_compact_dense_network(
        num_classes=0,
        num_quantiles=5,
        num_icl_layers=3,
        kv_heads=kv_heads,
        device=device,
    )
    moe_net = upcycle_kumo_network(
        dense_net,
        moe_layers=(1, 2),
        num_routed_experts=4,
        top_k=2,
        noise_std=0.05,
        generator=torch.Generator(device="cpu").manual_seed(99),
    ).train()
    moe_net.set_train_scope("moe_only")

    # Multi-table batch with distinct context lengths: 3 and 5 out of 7 rows.
    # Supervised query tokens = (7 - 3) + (7 - 5) = 6; total tokens = 14.
    for _, moe in moe_net.iter_moe_modules():
        moe.router.reset_step_load()

    x = torch.randn(2, 7, 3, device=device)
    y = torch.randn(2, 6, device=device)
    cat_mask = torch.zeros(2, 3, dtype=torch.bool, device=device)
    train_size = torch.tensor([3, 5], dtype=torch.int32, device=device)

    out = moe_net.forward_train(
        x=x,
        y=y,
        categorical_mask=cat_mask,
        train_size=train_size,
    )
    assert out.shape == (2, 7, 5)

    moe_modules = dict(moe_net.iter_moe_modules())
    assert int(moe_modules[1].router._step_load.sum().item()) == 14 * 2
    assert int(moe_modules[2].router._step_load.sum().item()) == 6 * 2

    # Single-table exact load vector parity between padded train_size and
    # unpadded train_size=None.
    x1 = torch.randn(1, 6, 3, device=device)
    y1_padded = torch.randn(1, 5, device=device)
    cat1 = torch.zeros(1, 3, dtype=torch.bool, device=device)
    ts1 = torch.tensor([3], dtype=torch.int32, device=device)

    for _, moe in moe_net.iter_moe_modules():
        moe.router.reset_step_load()
    out_padded = moe_net.forward_train(
        x=x1,
        y=y1_padded,
        categorical_mask=cat1,
        train_size=ts1,
    )
    padded_loads = {
        idx: moe.router._step_load.clone()
        for idx, moe in moe_net.iter_moe_modules()
    }

    for _, moe in moe_net.iter_moe_modules():
        moe.router.reset_step_load()
    out_unpadded = moe_net.forward_train(
        x=x1,
        y=y1_padded[:, :3],
        categorical_mask=cat1,
        train_size=None,
    )
    unpadded_loads = {
        idx: moe.router._step_load.clone()
        for idx, moe in moe_net.iter_moe_modules()
    }

    torch.testing.assert_close(
        out_padded[:, 3:],
        out_unpadded,
        rtol=1e-5,
        atol=1e-5,
    )
    for idx in (1, 2):
        assert torch.equal(padded_loads[idx], unpadded_loads[idx])


@withCUDA
def test_checkpoint_round_trip_and_legacy_onehot_folding(
    device: torch.device,
    tmp_path: Path,
) -> None:
    src = KumoTabularMoE(
        task=("classification", "regression"),
        size="small",
        moe_layers=(9, 11),
        num_routed_experts=4,
        top_k=2,
        pretrained=False,
        device=device,
    )
    _randomize_zero_params(src, std=0.02)
    with torch.no_grad():
        for task_net in src.models.values():
            moe_net = cast(_KumoTabularMoE, task_net)
            for idx, moe in moe_net.iter_moe_modules():
                moe.router.expert_bias.copy_(
                    torch.tensor([0.15, -0.05, -0.2, 0.1], device=device) * idx
                )
    src.eval()

    moe_config: dict[str, Any] = {
        "moe_layers": (9, 11),
        "num_routed_experts": 4,
        "top_k": 2,
    }
    cls_ckpt_path = tmp_path / "cls_moe.pt"
    reg_ckpt_path = tmp_path / "reg_moe.pt"
    raw_cls_path = tmp_path / "raw_cls_state.pt"

    torch.save(
        {
            "model": src.models[Task.classification].state_dict(),
            "task": Task.classification.value,
            "size": "small",
            "precision": "fp32",
            "moe_config": moe_config,
        },
        cls_ckpt_path,
    )
    torch.save(
        {
            "model": src.models[Task.regression].state_dict(),
            "task": Task.regression.value,
            "size": "small",
            "precision": "fp32",
            "moe_config": moe_config,
        },
        reg_ckpt_path,
    )
    torch.save(src.models[Task.classification].state_dict(), raw_cls_path)

    # 1) Single-task from_checkpoint reading task/size/moe_config metadata.
    loaded_cls = KumoTabularMoE.from_checkpoint(cls_ckpt_path, device=device)
    assert loaded_cls.tasks == frozenset({Task.classification})
    assert loaded_cls.size == "small"
    assert loaded_cls.moe_layers == (9, 11)
    assert loaded_cls.num_routed_experts == 4
    assert loaded_cls.top_k == 2

    # 2) Multi-task from_checkpoint mapping.
    loaded_both = KumoTabularMoE.from_checkpoint(
        {
            Task.classification: cls_ckpt_path,
            Task.regression: reg_ckpt_path,
        },
        device=device,
    )
    assert loaded_both.tasks == frozenset(
        {Task.classification, Task.regression}
    )

    # 3) Raw state_dict loading via __init__(checkpoint=...).
    loaded_raw = KumoTabularMoE(
        size="small",
        moe_layers=(9, 11),
        num_routed_experts=4,
        top_k=2,
        checkpoint=raw_cls_path,
        device=device,
    )
    assert loaded_raw.tasks == frozenset({Task.classification})

    x_ctx, x_qry = _features(Stype.categorical, device=device)
    y_cls = _cls_target(3, device=device)
    expected_cls = src(x_ctx, y_cls, x_qry, recipe=_recipe())
    for candidate in (loaded_cls, loaded_both, loaded_raw):
        actual_cls = candidate(x_ctx, y_cls, x_qry, recipe=_recipe())
        torch.testing.assert_close(
            actual_cls.numerical,
            expected_cls.numerical,
            rtol=1e-5,
            atol=1e-5,
        )

    x_reg_ctx, x_reg_qry = _features(Stype.numerical, device=device)
    y_reg = _reg_target(device=device)
    torch.testing.assert_close(
        loaded_both(x_reg_ctx, y_reg, x_reg_qry, recipe=_recipe()).numerical,
        src(x_reg_ctx, y_reg, x_reg_qry, recipe=_recipe()).numerical,
        rtol=1e-5,
        atol=1e-5,
    )

    # Non-persistent _step_load buffers must be real tensors on target device.
    loaded_cls_net = cast(
        _KumoTabularMoE, loaded_cls.models[Task.classification]
    )
    loaded_cls_net.train()
    for _, moe in loaded_cls_net.iter_moe_modules():
        assert moe.router._step_load.device == device
        moe.router.reset_step_load()

    # 4) Legacy OneHotLinear + .sdpa.query_scaling. + .0.inv_freq remapping.
    onehot_net = copy.deepcopy(
        cast(_KumoTabularMoE, src.models[Task.classification])
    ).eval()
    for block in (onehot_net.row_embedding, onehot_net.icl_block):
        assert isinstance(block.y_emb, Embedding)
        oh = _OneHotLinear(
            in_features=block.y_emb.num_embeddings,
            out_features=block.y_emb.embedding_dim,
            device=device,
        )
        with torch.no_grad():
            oh.weight.normal_(std=0.1)
            oh.bias.normal_(std=0.1)
        block.y_emb = oh

    legacy_state: dict[str, Tensor] = {}
    for key, value in onehot_net.state_dict().items():
        mapped = key.replace(".query_scaling.", ".sdpa.query_scaling.")
        if mapped == "row_embedding.rope.inv_freq":
            mapped = "row_embedding.row_blocks.0.inv_freq"
        legacy_state[mapped] = value

    legacy_path = tmp_path / "legacy_onehot.pt"
    torch.save({"model": legacy_state}, legacy_path)

    folded = KumoTabularMoE(
        task="classification",
        size="small",
        moe_layers=(9, 11),
        num_routed_experts=4,
        top_k=2,
        checkpoint=legacy_path,
        device=device,
    )
    folded_net = cast(_KumoTabularMoE, folded.models[Task.classification])
    folded_net.eval()

    x_raw = torch.randn(1, 5, 3, device=device)
    y_raw = torch.tensor([[0, 2, 1]], device=device)
    cat_raw = torch.tensor([[False, True, False]], device=device)
    x_raw = x_raw.where(~cat_raw[:, None], torch.randint_like(x_raw, 2))
    with torch.no_grad():
        torch.testing.assert_close(
            folded_net(x_raw, y_raw, cat_raw),
            onehot_net(x_raw, y_raw, cat_raw),
            rtol=1e-5,
            atol=1e-5,
        )


@withCUDA
def test_compile_fullgraph_inference_and_train(device: torch.device) -> None:
    if not torch._dynamo.is_dynamo_supported():
        pytest.skip("torch.compile is not supported on this Python/PyTorch")

    torch._dynamo.reset()
    try:
        model = KumoTabularMoE(
            task="classification",
            size="small",
            moe_layers=(8, 9, 10, 11),
            num_routed_experts=4,
            top_k=2,
            pretrained=False,
            device=device,
        )
        _randomize_zero_params(model, std=0.02)
        model.eval()

        x = torch.randn(24, 6, device=device)
        y = torch.arange(24, device=device).remainder(3).unsqueeze(-1)
        query = torch.randn(4, 6, device=device)

        eager_short = model(x[:16], y[:16], query[:1], recipe=_recipe())
        eager_long = model(x, y, query, recipe=_recipe())
        model.fit(x[:16], y[:16], recipe=_recipe())
        eager_cached = model.predict(query[:3])

        counter = CompileCounter()
        model.compile(backend=counter, fullgraph=True)

        compiled_short = model(x[:16], y[:16], query[:1], recipe=_recipe())
        torch.testing.assert_close(
            compiled_short.numerical,
            eager_short.numerical,
            rtol=1e-5,
            atol=1e-5,
        )
        assert counter.frame_count == 1

        # Re-running the same shape reuses the compiled graph without breaks.
        compiled_short_again = model(
            x[:16], y[:16], query[:1], recipe=_recipe()
        )
        torch.testing.assert_close(
            compiled_short_again.numerical,
            eager_short.numerical,
            rtol=1e-5,
            atol=1e-5,
        )
        assert counter.frame_count == 1

        compiled_long = model(x, y, query, recipe=_recipe())
        torch.testing.assert_close(
            compiled_long.numerical,
            eager_long.numerical,
            rtol=1e-5,
            atol=1e-5,
        )
        assert counter.frame_count == 2

        model.fit(x[:16], y[:16], recipe=_recipe())
        compiled_cached = model.predict(query[:3])
        torch.testing.assert_close(
            compiled_cached.numerical,
            eager_cached.numerical,
            rtol=1e-5,
            atol=1e-5,
        )
        assert counter.frame_count == 3

        # Compiled forward_train with frozen prefix and train_size masking.
        dense_train = _make_compact_dense_network(
            num_classes=3,
            num_quantiles=0,
            num_icl_layers=4,
            device=device,
        )
        train_net = upcycle_kumo_network(
            dense_train,
            moe_layers=(2, 3),
            num_routed_experts=4,
            top_k=2,
            noise_std=0.03,
            generator=torch.Generator(device="cpu").manual_seed(5),
        ).train()
        train_net.set_train_scope("moe_only")
        eager_net = copy.deepcopy(train_net).train()
        eager_net.set_train_scope("moe_only")

        xt = torch.randn(2, 8, 4, device=device)
        yt = torch.randint(3, (2, 6), device=device)
        ct = torch.zeros(2, 4, dtype=torch.bool, device=device)
        nc = torch.tensor([3, 4], device=device)
        ts = torch.tensor([4, 5], dtype=torch.int32, device=device)

        for _, moe in eager_net.iter_moe_modules():
            moe.router.reset_step_load()
        out_eager = eager_net.forward_train(
            x=xt,
            y=yt,
            categorical_mask=ct,
            num_columns=nc,
            train_size=ts,
        )
        out_eager.square().mean().backward()

        for _, moe in train_net.iter_moe_modules():
            moe.router.reset_step_load()
        train_counter = CompileCounter()
        compiled_train = torch.compile(
            train_net.forward_train,
            backend=train_counter,
            fullgraph=True,
        )
        out_compiled = compiled_train(
            x=xt,
            y=yt,
            categorical_mask=ct,
            num_columns=nc,
            train_size=ts,
        )
        out_compiled.square().mean().backward()
        assert train_counter.frame_count == 1

        torch.testing.assert_close(
            out_compiled,
            out_eager,
            rtol=1e-5,
            atol=1e-5,
        )
        for (idx, m_comp), (_, m_eager) in zip(
            train_net.iter_moe_modules(),
            eager_net.iter_moe_modules(),
            strict=True,
        ):
            assert torch.equal(
                m_comp.router._step_load,
                m_eager.router._step_load,
            ), f"load mismatch at layer {idx}"
            assert m_comp.w1.grad is not None
            assert m_eager.w1.grad is not None
            torch.testing.assert_close(
                m_comp.w1.grad,
                m_eager.w1.grad,
                rtol=1e-5,
                atol=1e-5,
            )
    finally:
        torch._dynamo.reset()


@onlyCUDA
def test_zero_host_device_sync_in_hot_paths() -> None:
    device = torch.device("cuda")
    dense_net = _make_compact_dense_network(
        num_classes=3,
        num_quantiles=0,
        num_icl_layers=4,
        device=device,
    )
    moe_net = upcycle_kumo_network(
        dense_net,
        moe_layers=(2, 3),
        num_routed_experts=4,
        top_k=2,
        noise_std=0.02,
        generator=torch.Generator(device="cpu").manual_seed(3),
    )

    x = torch.randn(2, 8, 4, device=device)
    y_train = torch.randint(3, (2, 6), device=device)
    y_eval = torch.randint(3, (2, 5), device=device)
    cat_mask = torch.zeros(2, 4, dtype=torch.bool, device=device)
    num_columns = torch.tensor([3, 4], device=device)
    train_size = torch.tensor([4, 5], dtype=torch.int32, device=device)

    # Warm up CUDA allocator and kernels once before enabling sync error mode.
    moe_net.train()
    moe_net.set_train_scope("moe_only")
    warm = moe_net.forward_train(
        x=x,
        y=y_train,
        categorical_mask=cat_mask,
        num_columns=num_columns,
        train_size=train_size,
    )
    warm.sum().backward()
    moe_net.zero_grad(set_to_none=True)
    torch.cuda.synchronize()

    prev_mode = torch.cuda.get_sync_debug_mode()
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=".*Synchronization debug mode is a prototype feature.*",
            category=UserWarning,
        )
        torch.cuda.set_sync_debug_mode("error")
    try:
        for _, moe in moe_net.iter_moe_modules():
            moe.router.reset_step_load()
        out_train = moe_net.forward_train(
            x=x,
            y=y_train,
            categorical_mask=cat_mask,
            num_columns=num_columns,
            train_size=train_size,
        )
        out_train.sum().backward()

        moe_net.eval()
        with torch.no_grad():
            out_eval = moe_net(x, y_eval, cat_mask)
    finally:
        torch.cuda.set_sync_debug_mode(prev_mode)

    assert out_train.shape == (2, 8, 3)
    assert out_eval.shape == (2, 3, 3)
