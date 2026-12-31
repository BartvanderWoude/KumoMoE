# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy

import pytest
import torch
from torch import Tensor
from torch.nn import GELU, Linear, Sequential

import sdm.nn.moe as moe_mod
from sdm.nn import (
    DeepSeekRouter,
    MoEMLP,
    RMSNorm,
    RouterMetrics,
    upcycle_mlp_to_moe,
)
from sdm.testing import withCUDA


def _make_dense_mlp(
    channels: int = 16,
    hidden_channels: int = 32,
    *,
    bias: bool = True,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> Sequential:
    mlp = Sequential(
        RMSNorm(channels, device=device, dtype=dtype),
        Linear(
            channels,
            hidden_channels,
            bias=bias,
            device=device,
            dtype=dtype,
        ),
        GELU(),
        Linear(
            hidden_channels,
            channels,
            bias=bias,
            device=device,
            dtype=dtype,
        ),
    )
    with torch.no_grad():
        for param in mlp.parameters():
            param.normal_(mean=0.0, std=0.25)
        norm = mlp[0]
        assert isinstance(norm, RMSNorm)
        assert norm.weight is not None
        norm.weight.uniform_(0.5, 1.5)
    return mlp


def _reference_grouped_mm(
    mat_a: Tensor,
    mat_b: Tensor,
    *,
    offs: Tensor,
) -> Tensor:
    starts = [0, *offs[:-1].tolist()]
    ends = offs.tolist()
    if mat_a.dim() == 2 and mat_b.dim() == 3:
        pieces: list[Tensor] = []
        for idx, (start, end) in enumerate(zip(starts, ends)):
            pieces.append(mat_a[start:end] @ mat_b[idx])
        return torch.cat(pieces, dim=0)
    if mat_a.dim() == 2 and mat_b.dim() == 2:
        mats: list[Tensor] = []
        for start, end in zip(starts, ends):
            mats.append(mat_a[:, start:end] @ mat_b[start:end, :])
        return torch.stack(mats, dim=0)
    raise AssertionError(f"Unexpected shapes: {mat_a.shape}, {mat_b.shape}")


@withCUDA
@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("routed_init_scale", [0.0, 0.5, 1.0])
def test_upcycle_zero_noise_preserves_dense_output(
    device: torch.device,
    bias: bool,
    routed_init_scale: float,
) -> None:
    dense = _make_dense_mlp(bias=bias, device=device).eval()
    moe = upcycle_mlp_to_moe(
        dense,
        num_routed_experts=8,
        top_k=2,
        routed_init_scale=routed_init_scale,
        noise_std=0.0,
    ).eval()

    x = torch.randn(3, 11, 16, device=device)
    torch.testing.assert_close(moe(x), dense(x), rtol=1e-5, atol=1e-5)


@withCUDA
def test_upcycle_rms_noise_perturbs_routed_weights_only(
    device: torch.device,
) -> None:
    dense = _make_dense_mlp(channels=32, hidden_channels=64, device=device)
    gen1 = torch.Generator(device="cpu").manual_seed(1234)
    gen2 = torch.Generator(device="cpu").manual_seed(1234)

    moe1 = upcycle_mlp_to_moe(
        dense,
        num_routed_experts=8,
        top_k=2,
        routed_init_scale=0.5,
        noise_std=0.01,
        generator=gen1,
    )
    moe2 = upcycle_mlp_to_moe(
        dense,
        num_routed_experts=8,
        top_k=2,
        routed_init_scale=0.5,
        noise_std=0.01,
        generator=gen2,
    )

    for p1, p2 in zip(moe1.parameters(), moe2.parameters()):
        assert torch.equal(p1, p2)

    fc1 = dense[1]
    fc2 = dense[3]
    assert isinstance(fc1, Linear)
    assert isinstance(fc2, Linear)
    assert fc1.bias is not None
    assert fc2.bias is not None

    shared_fc1 = moe1.shared_expert[0]
    shared_fc2 = moe1.shared_expert[2]
    assert isinstance(shared_fc1, Linear)
    assert isinstance(shared_fc2, Linear)
    torch.testing.assert_close(shared_fc1.weight, fc1.weight)
    torch.testing.assert_close(shared_fc1.bias, fc1.bias)
    torch.testing.assert_close(shared_fc2.weight, 0.5 * fc2.weight)
    torch.testing.assert_close(shared_fc2.bias, 0.5 * fc2.bias)

    assert moe1.b1 is not None
    assert moe1.b2 is not None
    for expert_idx in range(8):
        torch.testing.assert_close(moe1.b1[expert_idx], fc1.bias)
        torch.testing.assert_close(moe1.b2[expert_idx], 0.5 * fc2.bias)

    assert not torch.allclose(moe1.w1[0], moe1.w1[1])
    assert not torch.allclose(moe1.w2[0], moe1.w2[1])

    base_w1 = fc1.weight
    base_w2 = 0.5 * fc2.weight
    rel_w1 = (moe1.w1 - base_w1).pow(2).mean().sqrt() / base_w1.pow(
        2
    ).mean().sqrt()
    rel_w2 = (moe1.w2 - base_w2).pow(2).mean().sqrt() / base_w2.pow(
        2
    ).mean().sqrt()
    assert 0.007 < float(rel_w1.item()) < 0.013
    assert 0.007 < float(rel_w2.item()) < 0.013


def test_upcycle_validation_errors() -> None:
    bad_seq = Sequential(Linear(8, 16), GELU(), Linear(16, 8))
    with pytest.raises(TypeError):
        upcycle_mlp_to_moe(bad_seq)

    dense = _make_dense_mlp(device=torch.device("cpu"))
    with pytest.raises(ValueError, match="routed_init_scale"):
        upcycle_mlp_to_moe(dense, routed_init_scale=1.5)
    with pytest.raises(ValueError, match="top_k"):
        DeepSeekRouter(channels=8, num_experts=4, top_k=5)


@withCUDA
def test_deepseek_router_nudging_bias_and_unbiased_gates(
    device: torch.device,
) -> None:
    router = DeepSeekRouter(channels=8, num_experts=6, top_k=2, device=device)
    router.train()
    x = torch.randn(5, 8, device=device)

    idx_before, gates_before = router(x)
    torch.testing.assert_close(
        gates_before.sum(dim=-1),
        torch.ones(5, device=device),
        rtol=1e-5,
        atol=1e-5,
    )

    # Boosting two specific experts strongly with expert_bias forces selection
    # to those two experts while gate ratios reflect un-nudged sigmoid(z).
    with torch.no_grad():
        router.expert_bias.fill_(-10.0)
        router.expert_bias[1] = 10.0
        router.expert_bias[4] = 9.0

    router.reset_step_load()
    idx_after, gates_after = router(x)
    sorted_idx = idx_after.sort(dim=-1).values
    expected_pair = torch.tensor([[1, 4]] * 5, device=device)
    assert torch.equal(sorted_idx, expected_pair)

    raw_scores = (x.float() @ router.proj.weight.float().T).sigmoid()
    s_14 = raw_scores.gather(dim=-1, index=idx_after)
    expected_gates = s_14 / (s_14.sum(dim=-1, keepdim=True) + router.eps)
    torch.testing.assert_close(
        gates_after, expected_gates, rtol=1e-6, atol=1e-6
    )

    # Changing bias magnitudes without changing top-k leaves gates identical.
    with torch.no_grad():
        router.expert_bias[1] = 50.0
        router.expert_bias[4] = 2.0
    idx_same, gates_same = router(x)
    torch.testing.assert_close(
        gates_same.gather(dim=-1, index=idx_same.argsort(dim=-1)),
        gates_after.gather(dim=-1, index=idx_after.argsort(dim=-1)),
        rtol=1e-6,
        atol=1e-6,
    )
    assert not torch.equal(idx_before, idx_after)


@withCUDA
def test_router_masked_load_tracking_and_sign_step_update(
    device: torch.device,
) -> None:
    router = DeepSeekRouter(channels=4, num_experts=4, top_k=2, device=device)
    with torch.no_grad():
        router.expert_bias.copy_(
            torch.tensor([5.0, 4.0, -4.0, -5.0], device=device)
        )

    router.train()
    router.reset_step_load()
    x = torch.randn(2, 6, 4, device=device)
    mask = torch.tensor(
        [
            [False, False, False, True, True, False],
            [False, True, False, False, False, False],
        ],
        device=device,
    )
    router(x, token_mask=mask)

    # Only 3 tokens are unmasked -> 3 tokens * top_k(2) = 6 routed assignments
    # all landing on experts 0 and 1.
    expected_counts = torch.tensor([3, 3, 0, 0], device=device)
    assert torch.equal(router._step_load, expected_counts)

    # Eval mode must not mutate _step_load.
    router.eval()
    router(x, token_mask=mask)
    assert torch.equal(router._step_load, expected_counts)

    # Sign-step bias update nudges overloaded experts down (-gamma),
    # underloaded experts up (+gamma), and re-centers expert_bias to zero mean.
    used_counts = router.update_bias(rate=0.01)
    torch.testing.assert_close(used_counts, expected_counts.float())
    torch.testing.assert_close(
        router.expert_bias,
        torch.tensor([4.99, 3.99, -3.99, -4.99], device=device),
        rtol=1e-6,
        atol=1e-6,
    )
    assert abs(float(router.expert_bias.mean().item())) < 1e-6

    # Zero rate or zero counts must leave expert_bias untouched.
    before = router.expert_bias.clone()
    router.update_bias(rate=0.0)
    assert torch.equal(router.expert_bias, before)
    router.reset_step_load()
    router.update_bias(rate=0.01)
    assert torch.equal(router.expert_bias, before)

    # State dict persists expert_bias and excludes _step_load.
    state = router.state_dict()
    assert "expert_bias" in state
    assert "_step_load" not in state


@withCUDA
def test_moe_mlp_empty_tokens_and_metrics(device: torch.device) -> None:
    moe = MoEMLP(
        channels=8,
        hidden_channels=16,
        num_routed_experts=4,
        top_k=2,
        device=device,
    )
    moe.train()

    empty_x = torch.empty(2, 0, 8, device=device, requires_grad=True)
    empty_out = moe(empty_x)
    assert empty_out.shape == (2, 0, 8)
    empty_out.sum().backward()
    assert empty_x.grad is not None
    assert empty_x.grad.shape == (2, 0, 8)
    assert moe.w1.grad is not None
    assert float(moe.w1.grad.abs().sum().item()) == 0.0

    moe.zero_grad(set_to_none=True)
    moe.router.reset_step_load()
    x = torch.randn(4, 12, 8, device=device)
    out = moe(x)
    assert out.shape == (4, 12, 8)

    metrics = moe.last_metrics()
    assert isinstance(metrics, RouterMetrics)
    assert metrics.load_fractions.shape == (4,)
    torch.testing.assert_close(
        metrics.load_fractions.sum(),
        torch.tensor(1.0),
        rtol=1e-5,
        atol=1e-5,
    )
    assert 0.0 <= metrics.normalized_entropy <= 1.0
    assert metrics.max_over_mean_load >= 1.0 - 1e-6
    assert 1 <= metrics.active_experts <= 4
    assert metrics.routed_to_shared_rms > 0.0

    state = moe.state_dict()
    assert "router.expert_bias" in state
    assert "_last_shared_rms" not in state
    assert "_last_routed_rms" not in state


@withCUDA
@pytest.mark.parametrize("bias", [True, False])
def test_grouped_mm_and_multi_chunk_fallback_forward_backward_parity(
    device: torch.device,
    bias: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base = MoEMLP(
        channels=12,
        hidden_channels=24,
        num_routed_experts=6,
        top_k=2,
        bias=bias,
        device=device,
    )
    # Force multiple chunks in the fallback path.
    monkeypatch.setattr(moe_mod, "_FALLBACK_CHUNK_TOKENS", 5)

    moe_fallback = copy.deepcopy(base).train()
    moe_grouped = copy.deepcopy(base).train()

    x1 = torch.randn(3, 7, 12, device=device, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    grad_y = torch.randn(3, 7, 12, device=device)

    out_fallback = moe_fallback(x1)
    (out_fallback * grad_y).sum().backward()

    # Exercise _forward_grouped_mm and _GroupedLinear forward/backward via
    # real CUTLASS _grouped_mm on sm80+ fp16/bf16, or the exact reference
    # grouped GEMM on CPU / pre-sm80 GPUs.
    use_real_grouped = (
        device.type == "cuda"
        and hasattr(torch, "_grouped_mm")
        and torch.cuda.get_device_capability(device)[0] >= 8
    )
    if use_real_grouped:
        moe_grouped_bf16 = copy.deepcopy(base).to(torch.bfloat16).train()
        moe_ref_bf16 = copy.deepcopy(moe_grouped_bf16).train()
        xb1 = x1.detach().to(torch.bfloat16).requires_grad_(True)
        xb2 = x1.detach().to(torch.bfloat16).requires_grad_(True)
        gb = grad_y.to(torch.bfloat16)

        out_real = moe_grouped_bf16(xb1)
        (out_real * gb).sum().backward()

        monkeypatch.setattr(moe_mod, "_can_use_grouped_mm", lambda *_a: False)
        out_ref = moe_ref_bf16(xb2)
        (out_ref * gb).sum().backward()

        torch.testing.assert_close(out_real, out_ref, rtol=2e-2, atol=2e-2)
        assert xb1.grad is not None
        assert xb2.grad is not None
        torch.testing.assert_close(xb1.grad, xb2.grad, rtol=3e-2, atol=3e-2)
        assert moe_grouped_bf16.w1.grad is not None
        assert moe_ref_bf16.w1.grad is not None
        torch.testing.assert_close(
            moe_grouped_bf16.w1.grad,
            moe_ref_bf16.w1.grad,
            rtol=3e-2,
            atol=3e-2,
        )
    else:
        monkeypatch.setattr(moe_mod, "_can_use_grouped_mm", lambda *_a: True)
        monkeypatch.setattr(
            torch, "_grouped_mm", _reference_grouped_mm, raising=False
        )
        out_grouped = moe_grouped(x2)
        (out_grouped * grad_y).sum().backward()

        torch.testing.assert_close(
            out_grouped, out_fallback, rtol=1e-5, atol=1e-5
        )
        assert x1.grad is not None
        assert x2.grad is not None
        torch.testing.assert_close(x2.grad, x1.grad, rtol=1e-5, atol=1e-5)
        for (name, p_grp), (_, p_fb) in zip(
            moe_grouped.named_parameters(),
            moe_fallback.named_parameters(),
        ):
            assert p_grp.grad is not None, name
            assert p_fb.grad is not None, name
            torch.testing.assert_close(
                p_grp.grad, p_fb.grad, rtol=1e-5, atol=1e-5
            )


@withCUDA
@pytest.mark.parametrize("training", [False, True])
def test_moe_mlp_torch_compile_fullgraph(
    device: torch.device,
    training: bool,
) -> None:
    moe = MoEMLP(
        channels=16,
        hidden_channels=32,
        num_routed_experts=4,
        top_k=2,
        device=device,
    )
    moe.train(training)
    x = torch.randn(2, 9, 16, device=device)
    mask = torch.ones(2, 9, dtype=torch.bool, device=device)
    mask[:, :3] = False

    moe.router.reset_step_load()
    expected = moe(x, token_mask=mask)
    expected_load = moe.router._step_load.clone()

    moe.router.reset_step_load()
    compiled = torch.compile(moe, fullgraph=True, backend="eager")
    actual = compiled(x, token_mask=mask)

    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
    assert torch.equal(moe.router._step_load, expected_load)
