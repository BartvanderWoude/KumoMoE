# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import math
from typing import Literal, cast

import pytest
import torch
from torch import Tensor
from torch.nn import Linear, Parameter, Sequential
from train.kumo.tabular.optim import (
    BatchedMuon,
    configure_moe_optimizers,
    configure_optimizers,
)

from sdm.models.kumo.tabular.block import KumoTabularTransformerBlock
from sdm.models.kumo.tabular.model import _KumoTabular
from sdm.nn import DeepSeekRouter, LogScale, MoEMLP, upcycle_mlp_to_moe
from sdm.testing import withCUDA


def _make_compact_kumo(
    *,
    num_classes: int = 10,
    moe_layers: tuple[int, ...] = (2, 3),
    device: torch.device | str = "cpu",
) -> _KumoTabular:
    model = _KumoTabular(
        num_classes=num_classes,
        num_quantiles=0 if num_classes > 0 else 99,
        cell_channels=32,
        num_embedding_layers=2,
        num_embedding_heads=2,
        num_inducing_points=16,
        group_size=3,
        num_frequencies=8,
        num_readout_tokens=2,
        icl_channels=64,
        num_icl_layers=4,
        num_icl_heads=4,
        device=device,
    )
    for layer_idx in moe_layers:
        block = cast(
            KumoTabularTransformerBlock, model.icl_block.layers[layer_idx]
        )
        block.mlp = upcycle_mlp_to_moe(
            cast(Sequential, block.mlp),
            num_routed_experts=4,
            top_k=2,
            noise_std=0.01,
        )
    return model


def _apply_scope(
    model: _KumoTabular,
    scope: Literal["moe_only", "moe_and_upper", "full"],
    moe_layers: tuple[int, ...] = (2, 3),
) -> None:
    if scope == "moe_only":
        for param in model.parameters():
            param.requires_grad_(False)
        for layer_idx in moe_layers:
            block = cast(
                KumoTabularTransformerBlock,
                model.icl_block.layers[layer_idx],
            )
            assert block.mlp is not None
            for param in block.mlp.parameters():
                param.requires_grad_(True)
        return

    if scope == "moe_and_upper":
        for param in model.parameters():
            param.requires_grad_(False)
        first_moe = min(moe_layers)
        for layer in model.icl_block.layers[first_moe:]:
            for param in layer.parameters():
                param.requires_grad_(True)
        for param in model.icl_block.norm.parameters():
            param.requires_grad_(True)
        for param in model.icl_block.head.parameters():
            param.requires_grad_(True)
        return

    for name, param in model.named_parameters():
        param.requires_grad_(not name.endswith("rope.inv_freq"))


def test_batched_muon_validation_and_isinstance() -> None:
    p2 = Parameter(torch.randn(8, 16))
    p3 = Parameter(torch.randn(4, 8, 16))
    opt = BatchedMuon(
        [p2, p3],
        lr=1e-3,
        weight_decay=0.01,
        adjust_lr_fn="match_rms_adamw",
    )
    assert isinstance(opt, torch.optim.Muon)
    assert isinstance(opt, torch.optim.Optimizer)

    with pytest.raises(ValueError, match="2D and 3D"):
        BatchedMuon([Parameter(torch.randn(16))], lr=1e-3, weight_decay=0.01)

    with pytest.raises(ValueError, match="2D and 3D"):
        BatchedMuon(
            [Parameter(torch.randn(2, 4, 8, 16))],
            lr=1e-3,
            weight_decay=0.01,
        )

    with pytest.raises(ValueError, match="Learning rate"):
        BatchedMuon([p2], lr=-1e-3, weight_decay=0.01)

    with pytest.raises(ValueError, match="weight decay"):
        BatchedMuon([p2], lr=1e-3, weight_decay=-0.01)


@withCUDA
@pytest.mark.parametrize("adjust_lr_fn", [None, "original", "match_rms_adamw"])
def test_batched_muon_2d_unchanged_and_closure(
    device: torch.device,
    adjust_lr_fn: Literal["original", "match_rms_adamw"] | None,
) -> None:
    tall = Parameter(torch.randn(24, 12, device=device))
    wide = Parameter(torch.randn(12, 24, device=device))
    idle = Parameter(torch.randn(8, 8, device=device))
    idle_before = idle.detach().clone()

    tall_ref = Parameter(tall.detach().clone())
    wide_ref = Parameter(wide.detach().clone())

    opt = BatchedMuon(
        [tall, wide, idle],
        lr=2e-3,
        weight_decay=0.01,
        adjust_lr_fn=adjust_lr_fn,
    )
    opt_ref = torch.optim.Muon(
        [tall_ref, wide_ref],
        lr=2e-3,
        weight_decay=0.01,
        adjust_lr_fn=adjust_lr_fn,
    )

    for step_idx in range(3):
        g_tall = torch.randn_like(tall)
        g_wide = torch.randn_like(wide)

        tall.grad = g_tall.clone()
        wide.grad = g_wide.clone()
        idle.grad = None

        tall_ref.grad = g_tall.clone()
        wide_ref.grad = g_wide.clone()

        if step_idx == 0:
            returned = opt.step(lambda: 1.25)
            assert returned == 1.25
        else:
            assert opt.step() is None
        opt_ref.step()

    assert torch.equal(idle, idle_before)
    assert idle not in opt.state
    torch.testing.assert_close(tall, tall_ref, rtol=5e-4, atol=5e-5)
    torch.testing.assert_close(wide, wide_ref, rtol=5e-4, atol=5e-5)


@withCUDA
@pytest.mark.parametrize("adjust_lr_fn", [None, "original", "match_rms_adamw"])
@pytest.mark.parametrize("nesterov", [True, False])
def test_batched_muon_3d_matches_per_expert_2d(
    device: torch.device,
    adjust_lr_fn: Literal["original", "match_rms_adamw"] | None,
    nesterov: bool,
) -> None:
    num_experts = 6
    rows, cols = 32, 16
    lr = 4e-4
    weight_decay = 0.01

    # Batch two [E, rows, cols] up-projections, two [E, cols, rows]
    # down-projections, and a 2D shared-expert matrix in the same optimizer.
    w1_a = Parameter(torch.randn(num_experts, rows, cols, device=device))
    w1_b = Parameter(torch.randn(num_experts, rows, cols, device=device))
    w2_a = Parameter(torch.randn(num_experts, cols, rows, device=device))
    w2_b = Parameter(torch.randn(num_experts, cols, rows, device=device))
    shared_2d = Parameter(torch.randn(24, cols, device=device))

    # 2D BatchedMuon holding all unpacked 2D expert slices together.
    w1_a_slices: list[Tensor] = [
        Parameter(w1_a.detach()[e].clone()) for e in range(num_experts)
    ]
    w1_b_slices: list[Tensor] = [
        Parameter(w1_b.detach()[e].clone()) for e in range(num_experts)
    ]
    w2_a_slices: list[Tensor] = [
        Parameter(w2_a.detach()[e].clone()) for e in range(num_experts)
    ]
    w2_b_slices: list[Tensor] = [
        Parameter(w2_b.detach()[e].clone()) for e in range(num_experts)
    ]
    shared_2d_ref = Parameter(shared_2d.detach().clone())

    # Independent single-expert 2D BatchedMuon instances (one per expert).
    w1_a_indep: list[Tensor] = [
        Parameter(w1_a.detach()[e].clone()) for e in range(num_experts)
    ]
    w2_a_indep: list[Tensor] = [
        Parameter(w2_a.detach()[e].clone()) for e in range(num_experts)
    ]

    opt_3d = BatchedMuon(
        [w1_a, w1_b, w2_a, w2_b, shared_2d],
        lr=lr,
        weight_decay=weight_decay,
        adjust_lr_fn=adjust_lr_fn,
        nesterov=nesterov,
    )
    opt_2d_batched = BatchedMuon(
        [
            *w1_a_slices,
            *w1_b_slices,
            *w2_a_slices,
            *w2_b_slices,
            shared_2d_ref,
        ],
        lr=lr,
        weight_decay=weight_decay,
        adjust_lr_fn=adjust_lr_fn,
        nesterov=nesterov,
    )
    opts_2d_indep = [
        BatchedMuon(
            [w1_a_indep[e], w2_a_indep[e]],
            lr=lr,
            weight_decay=weight_decay,
            adjust_lr_fn=adjust_lr_fn,
            nesterov=nesterov,
        )
        for e in range(num_experts)
    ]

    for _ in range(4):
        g_w1_a = torch.randn_like(w1_a)
        g_w1_b = torch.randn_like(w1_b)
        g_w2_a = torch.randn_like(w2_a)
        g_w2_b = torch.randn_like(w2_b)
        g_shared = torch.randn_like(shared_2d)

        w1_a.grad = g_w1_a.clone()
        w1_b.grad = g_w1_b.clone()
        w2_a.grad = g_w2_a.clone()
        w2_b.grad = g_w2_b.clone()
        shared_2d.grad = g_shared.clone()

        for e in range(num_experts):
            w1_a_slices[e].grad = g_w1_a[e].clone()
            w1_b_slices[e].grad = g_w1_b[e].clone()
            w2_a_slices[e].grad = g_w2_a[e].clone()
            w2_b_slices[e].grad = g_w2_b[e].clone()
            w1_a_indep[e].grad = g_w1_a[e].clone()
            w2_a_indep[e].grad = g_w2_a[e].clone()
        shared_2d_ref.grad = g_shared.clone()

        opt_3d.step()
        opt_2d_batched.step()
        for opt_e in opts_2d_indep:
            opt_e.step()

    # Bit-identical updates and momentum buffers against batched 2D slices on
    # both CPU and CUDA.
    assert torch.equal(w1_a, torch.stack(w1_a_slices))
    assert torch.equal(w1_b, torch.stack(w1_b_slices))
    assert torch.equal(w2_a, torch.stack(w2_a_slices))
    assert torch.equal(w2_b, torch.stack(w2_b_slices))
    assert torch.equal(shared_2d, shared_2d_ref)

    for param_3d, slices_2d in (
        (w1_a, w1_a_slices),
        (w1_b, w1_b_slices),
        (w2_a, w2_a_slices),
        (w2_b, w2_b_slices),
    ):
        buf_3d = opt_3d.state[param_3d]["momentum_buffer"]
        buf_2d = torch.stack(
            [opt_2d_batched.state[p]["momentum_buffer"] for p in slices_2d]
        )
        assert torch.equal(buf_3d, buf_2d)

    # Against single-matrix independent 2D optimizers (B=1 vs B=B_params*E in
    # bfloat16 baddbmm), momentum buffers are bit-identical everywhere and
    # parameter updates match within bfloat16 GEMM rounding.
    for e in range(num_experts):
        assert torch.equal(
            opt_3d.state[w1_a]["momentum_buffer"][e],
            opts_2d_indep[e].state[w1_a_indep[e]]["momentum_buffer"],
        )
        assert torch.equal(
            opt_3d.state[w2_a]["momentum_buffer"][e],
            opts_2d_indep[e].state[w2_a_indep[e]]["momentum_buffer"],
        )
    torch.testing.assert_close(
        w1_a, torch.stack(w1_a_indep), rtol=1e-4, atol=1e-4
    )
    torch.testing.assert_close(
        w2_a, torch.stack(w2_a_indep), rtol=1e-4, atol=1e-4
    )


def test_batched_muon_state_dict_roundtrip() -> None:
    p3 = Parameter(torch.randn(4, 16, 8))
    p2 = Parameter(torch.randn(16, 8))
    opt = BatchedMuon(
        [p3, p2],
        lr=1e-3,
        weight_decay=0.01,
        adjust_lr_fn="match_rms_adamw",
    )

    p3.grad = torch.randn_like(p3)
    p2.grad = torch.randn_like(p2)
    opt.step()

    saved_p3 = p3.detach().clone()
    saved_p2 = p2.detach().clone()
    saved_state = copy.deepcopy(opt.state_dict())

    g3_next = torch.randn_like(p3)
    g2_next = torch.randn_like(p2)
    p3.grad = g3_next.clone()
    p2.grad = g2_next.clone()
    opt.step()

    p3_resumed = Parameter(saved_p3)
    p2_resumed = Parameter(saved_p2)
    opt_resumed = BatchedMuon(
        [p3_resumed, p2_resumed],
        lr=1e-3,
        weight_decay=0.01,
        adjust_lr_fn="match_rms_adamw",
    )
    opt_resumed.load_state_dict(saved_state)
    p3_resumed.grad = g3_next.clone()
    p2_resumed.grad = g2_next.clone()
    opt_resumed.step()

    assert torch.equal(p3_resumed, p3)
    assert torch.equal(p2_resumed, p2)
    assert torch.equal(
        opt_resumed.state[p3_resumed]["momentum_buffer"],
        opt.state[p3]["momentum_buffer"],
    )


@withCUDA
@pytest.mark.parametrize("num_classes", [10, 0])
@pytest.mark.parametrize("scope", ["moe_only", "moe_and_upper", "full"])
def test_configure_moe_optimizers_partitioning(
    device: torch.device,
    num_classes: int,
    scope: Literal["moe_only", "moe_and_upper", "full"],
) -> None:
    moe_layers = (2, 3)
    model = _make_compact_kumo(
        num_classes=num_classes,
        moe_layers=moe_layers,
        device=device,
    )
    _apply_scope(model, scope, moe_layers=moe_layers)

    lr = 4e-5
    router_lr_mult = 5.0
    optimizers, schedulers = configure_moe_optimizers(
        model,
        lr=lr,
        router_lr_mult=router_lr_mult,
        warmup_proportion=0.0,
        max_steps=100,
        lr_end_factor=0.01,
    )

    assert len(optimizers) == 2
    assert len(schedulers) == 2
    muon_opt, adamw_opt = optimizers
    assert isinstance(muon_opt, BatchedMuon)
    assert isinstance(adamw_opt, torch.optim.AdamW)

    # Every trainable parameter must appear once and frozen parameters never.
    trainable_ids = {
        id(param) for param in model.parameters() if param.requires_grad
    }
    frozen_ids = {
        id(param) for param in model.parameters() if not param.requires_grad
    }
    assigned_list = [
        id(param)
        for opt in optimizers
        for group in opt.param_groups
        for param in group["params"]
    ]
    assert len(assigned_list) == len(set(assigned_list))
    assert set(assigned_list) == trainable_ids
    assert not (set(assigned_list) & frozen_ids)

    muon_group = muon_opt.param_groups[0]
    assert muon_group["initial_lr"] == pytest.approx(lr)
    assert muon_group["lr"] == pytest.approx(lr)
    assert muon_group["weight_decay"] == pytest.approx(0.01)
    assert muon_group["adjust_lr_fn"] == "match_rms_adamw"
    muon_assigned = {id(p) for p in muon_group["params"]}

    expected_moe_muon: set[int] = set()
    expected_router: set[int] = set()
    expected_moe_no_decay: set[int] = set()
    for layer_idx in moe_layers:
        block = cast(
            KumoTabularTransformerBlock,
            model.icl_block.layers[layer_idx],
        )
        moe = cast(MoEMLP, block.mlp)
        shared_fc1 = cast(Linear, moe.shared_expert[0])
        shared_fc2 = cast(Linear, moe.shared_expert[2])
        expected_moe_muon.update(
            {
                id(moe.w1),
                id(moe.w2),
                id(shared_fc1.weight),
                id(shared_fc2.weight),
            }
        )
        expected_router.add(id(moe.router.proj.weight))
        assert moe.norm.weight is not None
        assert shared_fc1.bias is not None
        assert shared_fc2.bias is not None
        assert moe.b1 is not None
        assert moe.b2 is not None
        expected_moe_no_decay.update(
            {
                id(moe.norm.weight),
                id(shared_fc1.bias),
                id(shared_fc2.bias),
                id(moe.b1),
                id(moe.b2),
            }
        )

    assert expected_moe_muon <= muon_assigned

    router_group = adamw_opt.param_groups[0]
    assert router_group["initial_lr"] == pytest.approx(lr * router_lr_mult)
    assert router_group["lr"] == pytest.approx(lr * router_lr_mult)
    assert router_group["weight_decay"] == 0.0
    assert {id(p) for p in router_group["params"]} == expected_router
    assert adamw_opt.defaults["fused"] is (device.type == "cuda")

    if scope == "moe_only":
        # Decay group is empty in moe_only and must be omitted from AdamW.
        assert len(adamw_opt.param_groups) == 2
        assert muon_assigned == expected_moe_muon
        no_decay_group = adamw_opt.param_groups[1]
        assert no_decay_group["initial_lr"] == pytest.approx(lr)
        assert no_decay_group["weight_decay"] == 0.0
        assert {
            id(p) for p in no_decay_group["params"]
        } == expected_moe_no_decay
        return

    assert len(adamw_opt.param_groups) == 3
    decay_group = adamw_opt.param_groups[1]
    no_decay_group = adamw_opt.param_groups[2]
    assert decay_group["initial_lr"] == pytest.approx(lr)
    assert decay_group["weight_decay"] == pytest.approx(0.01)
    assert no_decay_group["initial_lr"] == pytest.approx(lr)
    assert no_decay_group["weight_decay"] == 0.0

    decay_assigned = {id(p) for p in decay_group["params"]}
    no_decay_assigned = {id(p) for p in no_decay_group["params"]}

    # MoE 2D biases (b1, b2) and norms must stay in no_decay, never decay.
    assert expected_moe_no_decay <= no_decay_assigned
    assert not (expected_moe_no_decay & decay_assigned)

    # Output head weights and LogScale parameters go to AdamW decay; head
    # biases go to AdamW no_decay.
    head_fc1 = cast(Linear, model.icl_block.head[0])
    head_fc2 = cast(Linear, model.icl_block.head[2])
    assert id(head_fc1.weight) in decay_assigned
    assert id(head_fc2.weight) in decay_assigned
    assert head_fc1.bias is not None
    assert head_fc2.bias is not None
    assert id(head_fc1.bias) in no_decay_assigned
    assert id(head_fc2.bias) in no_decay_assigned

    upper_block = cast(
        KumoTabularTransformerBlock,
        model.icl_block.layers[moe_layers[0]],
    )
    assert id(upper_block.attn.qkv_lin.weight) in muon_assigned
    assert id(upper_block.attn.out_lin.weight) in muon_assigned
    upper_scale = cast(LogScale, upper_block.attn.query_scaling)
    assert id(upper_scale.head_scale) in decay_assigned

    if scope == "full":
        cell_emb = model.row_embedding.cell_embedding
        assert id(cell_emb.num_freq) in no_decay_assigned
        assert id(cell_emb.cat_freq) in no_decay_assigned
        assert id(model.row_embedding.readout_token) in decay_assigned
        if num_classes > 0:
            assert model.row_embedding.y_emb is not None
            assert model.icl_block.y_emb is not None
            assert id(model.row_embedding.y_emb.weight) in decay_assigned
            assert id(model.icl_block.y_emb.weight) in decay_assigned
        else:
            assert model.row_embedding.y_lin is not None
            assert model.icl_block.y_lin is not None
            assert id(model.row_embedding.y_lin.weight) in decay_assigned
            assert id(model.icl_block.y_lin.weight) in decay_assigned


def test_configure_moe_optimizers_omits_empty_optimizers() -> None:
    # 1) Router-only trainable -> omit BatchedMuon.
    moe = MoEMLP(
        channels=16,
        hidden_channels=32,
        num_routed_experts=4,
        top_k=2,
    )
    for param in moe.parameters():
        param.requires_grad_(False)
    moe.router.proj.weight.requires_grad_(True)

    opts_router, scheds_router = configure_moe_optimizers(
        moe,
        lr=4e-5,
        router_lr_mult=5.0,
        warmup_proportion=0.05,
        max_steps=100,
        lr_end_factor=0.01,
    )
    assert len(opts_router) == 1
    assert len(scheds_router) == 1
    assert isinstance(opts_router[0], torch.optim.AdamW)
    assert len(opts_router[0].param_groups) == 1
    assert opts_router[0].param_groups[0]["initial_lr"] == pytest.approx(2e-4)
    assert opts_router[0].param_groups[0]["weight_decay"] == 0.0

    # 2) Muon-only trainable -> omit AdamW.
    moe_no_bias = MoEMLP(
        channels=16,
        hidden_channels=32,
        num_routed_experts=4,
        top_k=2,
        bias=False,
    )
    for param in moe_no_bias.parameters():
        param.requires_grad_(False)
    moe_no_bias.w1.requires_grad_(True)
    moe_no_bias.w2.requires_grad_(True)

    opts_muon, scheds_muon = configure_moe_optimizers(
        moe_no_bias,
        lr=4e-5,
        warmup_proportion=0.05,
        max_steps=100,
        lr_end_factor=0.01,
    )
    assert len(opts_muon) == 1
    assert len(scheds_muon) == 1
    assert isinstance(opts_muon[0], BatchedMuon)

    # 3) Completely frozen -> both omitted.
    for param in moe_no_bias.parameters():
        param.requires_grad_(False)
    opts_empty, scheds_empty = configure_moe_optimizers(
        moe_no_bias,
        lr=4e-5,
        warmup_proportion=0.05,
        max_steps=100,
        lr_end_factor=0.01,
    )
    assert opts_empty == []
    assert scheds_empty == []


@withCUDA
def test_configure_moe_optimizers_schedule_and_step(
    device: torch.device,
) -> None:
    router = DeepSeekRouter(channels=16, num_experts=4, top_k=2, device=device)
    moe = MoEMLP(
        channels=16,
        hidden_channels=32,
        num_routed_experts=4,
        top_k=2,
        device=device,
    )
    frozen_linear = Linear(16, 16, device=device)
    for param in frozen_linear.parameters():
        param.requires_grad_(False)
    frozen_weight_before = frozen_linear.weight.detach().clone()

    container = torch.nn.ModuleDict(
        {"moe": moe, "extra_router": router, "frozen": frozen_linear}
    )

    lr = 4e-5
    router_lr_mult = 5.0
    max_steps = 20
    warmup_proportion = 0.2
    lr_end_factor = 0.01
    warmup_steps = round(warmup_proportion * max_steps)

    optimizers, schedulers = configure_moe_optimizers(
        container,
        lr=lr,
        router_lr_mult=router_lr_mult,
        warmup_proportion=warmup_proportion,
        max_steps=max_steps,
        lr_end_factor=lr_end_factor,
    )
    muon_opt, adamw_opt = optimizers

    # Step 0 starts at 0.0 during linear warmup.
    assert muon_opt.param_groups[0]["lr"] == pytest.approx(0.0)
    assert adamw_opt.param_groups[0]["lr"] == pytest.approx(0.0)

    w1_before = moe.w1.detach().clone()
    router_before = moe.router.proj.weight.detach().clone()
    b1_before = cast(Parameter, moe.b1).detach().clone()

    for step in range(1, max_steps + 1):
        for opt in optimizers:
            opt.zero_grad(set_to_none=True)
        x = torch.randn(3, 7, 16, device=device)
        _, extra_gates = router(x)
        loss = moe(x).pow(2).mean() + extra_gates.pow(2).mean()
        loss.backward()
        for opt in optimizers:
            opt.step()
        for sched in schedulers:
            sched.step()

        if step < warmup_steps:
            expected_factor = step / warmup_steps
        else:
            progress = min(
                1.0, (step - warmup_steps) / (max_steps - warmup_steps)
            )
            expected_factor = lr_end_factor + (1 - lr_end_factor) * 0.5 * (
                1 + math.cos(math.pi * progress)
            )

        base_lr = muon_opt.param_groups[0]["lr"]
        router_lr = adamw_opt.param_groups[0]["lr"]
        no_decay_lr = adamw_opt.param_groups[1]["lr"]
        assert base_lr == pytest.approx(lr * expected_factor)
        assert no_decay_lr == pytest.approx(lr * expected_factor)
        assert router_lr == pytest.approx(
            lr * router_lr_mult * expected_factor
        )

    assert not torch.equal(moe.w1, w1_before)
    assert not torch.equal(moe.router.proj.weight, router_before)
    assert not torch.equal(cast(Parameter, moe.b1), b1_before)
    assert torch.equal(frozen_linear.weight, frozen_weight_before)


def test_configure_optimizers_dense_intact() -> None:
    dense = _make_compact_kumo(num_classes=10, moe_layers=())
    opts_orig, scheds_orig = configure_optimizers(
        dense,
        lr=3e-4,
        warmup_proportion=0.05,
        max_steps=100,
        lr_end_factor=0.0,
    )
    opts_moe, scheds_moe = configure_moe_optimizers(
        dense,
        lr=3e-4,
        warmup_proportion=0.05,
        max_steps=100,
        lr_end_factor=0.0,
    )
    assert len(opts_orig) == 2
    assert len(scheds_orig) == 2
    assert len(opts_moe) == 2
    assert len(scheds_moe) == 2

    for opt_a, opt_b in zip(opts_orig, opts_moe):
        assert type(opt_a) is type(opt_b)
        assert len(opt_a.param_groups) == len(opt_b.param_groups)
        for grp_a, grp_b in zip(opt_a.param_groups, opt_b.param_groups):
            assert [id(p) for p in grp_a["params"]] == [
                id(p) for p in grp_b["params"]
            ]
            assert grp_a["initial_lr"] == pytest.approx(grp_b["initial_lr"])
            assert grp_a["weight_decay"] == pytest.approx(
                grp_b["weight_decay"]
            )
