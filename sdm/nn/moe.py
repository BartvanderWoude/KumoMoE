# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sparse Mixture-of-Experts MLP and DeepSeek auxiliary-loss-free router."""

import math
from typing import Any, NamedTuple, cast

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.nn import GELU, Linear, Parameter, Sequential

from sdm.nn.rms_norm import RMSNorm

_FALLBACK_CHUNK_TOKENS = 2048


class RouterMetrics(NamedTuple):
    """Per-layer routing diagnostics computed outside model hot paths.

    Attributes:
        load_fractions: Float32 share of routed assignments per expert with
            shape ``[E]``.
        normalized_entropy: Shannon entropy of ``load_fractions`` divided by
            ``ln(E)``, in ``[0, 1]``.
        max_over_mean_load: Ratio ``max_i(c_i) / mean(c)`` (``1.0`` is
            uniform; ``0.0`` when no tokens were routed).
        active_experts: Number of experts with ``c_i > 0``.
        bias_min: Minimum entry of ``expert_bias``.
        bias_max: Maximum entry of ``expert_bias``.
        routed_to_shared_rms: Ratio of routed output RMS to shared output RMS
            from the most recent training forward pass.
    """

    load_fractions: Tensor
    normalized_entropy: float
    max_over_mean_load: float
    active_experts: int
    bias_min: float
    bias_max: float
    routed_to_shared_rms: float


class DeepSeekRouter(torch.nn.Module):
    """Auxiliary-loss-free sigmoid top-k router with sign-step nudging bias.

    Computes sigmoid expert affinities in ``float32``, selects top-``k``
    experts using ``scores + expert_bias``, and normalizes the un-nudged
    affinities of the selected experts so ``expert_bias`` steers assignments
    without distorting gating weights.

    Args:
        channels: Number of input feature channels.
        num_experts: Total number of routed experts ``E``.
        top_k: Number of active routed experts ``k`` selected per token.
        init_std: Standard deviation for normal initialization of the router
            projection weights.
        eps: Small denominator constant for gate normalization.
        device: Target device for parameters and buffers.
        dtype: Optional parameter dtype (defaults to ``torch.float32``).
    """

    expert_bias: Tensor
    _step_load: Tensor

    def __init__(
        self,
        channels: int,
        num_experts: int,
        top_k: int = 2,
        init_std: float = 0.01,
        eps: float = 1e-9,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        if not (1 <= top_k <= num_experts):
            raise ValueError(
                f"'top_k' must satisfy 1 <= top_k <= num_experts "
                f"(got top_k={top_k}, num_experts={num_experts})"
            )

        self.channels = channels
        self.num_experts = num_experts
        self.top_k = top_k
        self.init_std = init_std
        self.eps = eps

        proj_dtype = torch.float32 if dtype is None else dtype
        self.proj = Linear(
            channels,
            num_experts,
            bias=False,
            device=device,
            dtype=proj_dtype,
        )
        torch.nn.init.normal_(self.proj.weight, mean=0.0, std=init_std)

        self.register_buffer(
            "expert_bias",
            torch.zeros(num_experts, device=device, dtype=torch.float32),
            persistent=True,
        )
        self.register_buffer(
            "_step_load",
            torch.zeros(num_experts, device=device, dtype=torch.int64),
            persistent=False,
        )

    def forward(
        self,
        x: Tensor,  # [..., D]
        *,
        token_mask: Tensor | None = None,  # [...]
    ) -> tuple[Tensor, Tensor]:  # ([..., k], [..., k])
        """Route input tokens to their top-k experts.

        Args:
            x: Normalized token representations of shape ``[..., channels]``.
            token_mask: Optional boolean mask of shape ``[...]`` selecting
                supervised tokens to include in ``_step_load`` during training.

        Returns:
            Tuple ``(top_indices, gates)`` each of shape ``[..., top_k]``.
        """
        if x.device.type in {"cuda", "cpu"}:
            with torch.autocast(device_type=x.device.type, enabled=False):
                logits = F.linear(x.float(), self.proj.weight.float())
        else:
            logits = F.linear(x.float(), self.proj.weight.float())

        scores = logits.sigmoid()  # [..., E]
        selection_scores = scores + self.expert_bias.float()  # [..., E]
        top_indices = selection_scores.topk(self.top_k, dim=-1).indices
        top_scores = scores.gather(dim=-1, index=top_indices)  # [..., k]
        gates = top_scores / (top_scores.sum(dim=-1, keepdim=True) + self.eps)
        gates = gates.to(x.dtype)

        if self.training:
            flat_indices = top_indices.reshape(-1, self.top_k)  # [N, k]
            if token_mask is not None:
                valid = token_mask.reshape(-1, 1)  # [N, 1]
                if not torch.compiler.is_compiling() and valid.size(
                    0
                ) != flat_indices.size(0):
                    raise ValueError(
                        "'token_mask' must match the leading dimensions of "
                        f"'x' (got {valid.size(0)} mask elements for "
                        f"{flat_indices.size(0)} tokens)"
                    )
                bins = torch.where(
                    valid, flat_indices, self.num_experts
                ).reshape(-1)
                counts = self._step_load.new_zeros(self.num_experts + 1)
                counts.scatter_add_(
                    0,
                    bins,
                    torch.ones_like(bins, dtype=torch.int64),
                )
                self._step_load.add_(counts[: self.num_experts])
            else:
                flat = flat_indices.reshape(-1)
                self._step_load.scatter_add_(
                    0,
                    flat,
                    torch.ones_like(flat, dtype=torch.int64),
                )

        return top_indices, gates

    def reset_step_load(self) -> None:
        """Zero the accumulated per-step expert assignment counts."""
        self._step_load.zero_()

    @torch.no_grad()
    def update_bias(
        self,
        rate: float,
        *,
        counts: Tensor | None = None,
    ) -> Tensor:
        """Apply one DeepSeek sign-step nudging update to ``expert_bias``.

        Args:
            rate: Sign-step update magnitude ``gamma``. When ``rate <= 0`` or
                zero tokens were routed, ``expert_bias`` is unchanged.
            counts: Optional pre-reduced expert assignment counts of shape
                ``[num_experts]``. Defaults to ``_step_load``.

        Returns:
            Float32 count vector of shape ``[num_experts]`` used for the
            update.
        """
        load = (
            self._step_load
            if counts is None
            else counts.to(device=self.expert_bias.device)
        )
        if load.shape != (self.num_experts,):
            raise ValueError(
                f"'counts' must have shape ({self.num_experts},) "
                f"(got {tuple(load.shape)})"
            )

        c = load.float()
        if rate <= 0.0:
            return c

        total = c.sum()
        mean_c = total / self.num_experts
        updated = self.expert_bias.float() + rate * (mean_c - c).sign()
        updated = updated - updated.mean()
        new_bias = torch.where(total > 0, updated, self.expert_bias.float())
        self.expert_bias.copy_(new_bias.to(self.expert_bias.dtype))
        return c


class _GroupedLinear(torch.autograd.Function):
    """Autograd wrapper around ``torch._grouped_mm`` for sorted tokens."""

    @staticmethod
    def forward(
        ctx: Any,
        x_sorted: Tensor,  # [M, in_features]
        weight: Tensor,  # [E, out_features, in_features]
        offs: Tensor,  # [E], int32 cumulative token counts
    ) -> Tensor:
        x_contig = x_sorted.contiguous()
        w_contig = weight.contiguous()
        ctx.save_for_backward(x_contig, w_contig, offs)
        return torch._grouped_mm(
            x_contig,
            w_contig.transpose(-1, -2),
            offs=offs,
        )

    @staticmethod
    def backward(
        ctx: Any,
        *grad_outputs: Any,
    ) -> tuple[Tensor | None, Tensor | None, None]:
        (grad_out,) = grad_outputs
        x_contig, w_contig, offs = ctx.saved_tensors
        grad_out_contig = grad_out.contiguous()

        grad_x: Tensor | None = None
        grad_w: Tensor | None = None

        if ctx.needs_input_grad[0]:
            grad_x = torch._grouped_mm(
                grad_out_contig,
                w_contig,
                offs=offs,
            )
        if ctx.needs_input_grad[1]:
            # [in, M] @ [M, out] grouped by offs -> [E, in, out]
            grad_w_t = torch._grouped_mm(
                x_contig.transpose(0, 1),
                grad_out_contig,
                offs=offs,
            )
            grad_w = grad_w_t.transpose(-1, -2).contiguous()

        return grad_x, grad_w, None


def _can_use_grouped_mm(x: Tensor, compute_dtype: torch.dtype) -> bool:
    """Check whether CUTLASS ``torch._grouped_mm`` is supported for ``x``."""
    if not hasattr(torch, "_grouped_mm") or not x.is_cuda:
        return False
    if compute_dtype not in {torch.bfloat16, torch.float16}:
        return False
    major, _ = torch.cuda.get_device_capability(x.device)
    return major >= 8


class MoEMLP(torch.nn.Module):
    """Pre-norm MoE MLP with 1 shared expert and E routed experts.

    Applies a single hoisted :class:`~sdm.nn.RMSNorm` to the input, evaluates
    one always-active shared two-layer GELU MLP alongside ``top_k`` routed
    two-layer GELU experts chosen by :class:`DeepSeekRouter`, and returns their
    sum.

    Args:
        channels: Number of input and output channels ``D``.
        hidden_channels: Hidden expansion width of each expert MLP.
        num_routed_experts: Number of routed experts ``E``.
        top_k: Number of routed experts ``k`` activated per token.
        router_init_std: Standard deviation for router weight initialization.
        bias: Whether linear projections in shared and routed experts include
            additive bias parameters.
        device: Target device for parameters and buffers.
        dtype: Optional parameter dtype.
    """

    b1: Parameter | None
    b2: Parameter | None
    _last_shared_rms: Tensor
    _last_routed_rms: Tensor

    def __init__(
        self,
        channels: int,
        hidden_channels: int,
        num_routed_experts: int = 8,
        top_k: int = 2,
        router_init_std: float = 0.01,
        bias: bool = True,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        factory_kwargs: dict[str, Any] = {"device": device, "dtype": dtype}

        self.channels = channels
        self.hidden_channels = hidden_channels
        self.num_routed_experts = num_routed_experts
        self.top_k = top_k

        self.norm = RMSNorm(channels, **factory_kwargs)
        self.router = DeepSeekRouter(
            channels=channels,
            num_experts=num_routed_experts,
            top_k=top_k,
            init_std=router_init_std,
            device=device,
            dtype=dtype,
        )
        self.shared_expert = Sequential(
            Linear(channels, hidden_channels, bias=bias, **factory_kwargs),
            GELU(),
            Linear(hidden_channels, channels, bias=bias, **factory_kwargs),
        )

        self.w1 = Parameter(
            torch.empty(
                (num_routed_experts, hidden_channels, channels),
                **factory_kwargs,
            )
        )
        self.w2 = Parameter(
            torch.empty(
                (num_routed_experts, channels, hidden_channels),
                **factory_kwargs,
            )
        )
        if bias:
            self.b1 = Parameter(
                torch.empty(
                    (num_routed_experts, hidden_channels),
                    **factory_kwargs,
                )
            )
            self.b2 = Parameter(
                torch.empty(
                    (num_routed_experts, channels),
                    **factory_kwargs,
                )
            )
        else:
            self.register_parameter("b1", None)
            self.register_parameter("b2", None)

        self.register_buffer(
            "_last_shared_rms",
            torch.zeros((), device=device, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "_last_routed_rms",
            torch.zeros((), device=device, dtype=torch.float32),
            persistent=False,
        )

        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize routed expert weights and biases with uniform bounds."""
        bound1 = 1.0 / math.sqrt(self.channels)
        bound2 = 1.0 / math.sqrt(self.hidden_channels)
        torch.nn.init.uniform_(self.w1, -bound1, bound1)
        torch.nn.init.uniform_(self.w2, -bound2, bound2)
        if self.b1 is not None:
            torch.nn.init.uniform_(self.b1, -bound1, bound1)
        if self.b2 is not None:
            torch.nn.init.uniform_(self.b2, -bound2, bound2)

    def _forward_grouped_mm(
        self,
        u_flat: Tensor,  # [N, D]
        top_indices: Tensor,  # [N, k]
        gates: Tensor,  # [N, k]
        compute_dtype: torch.dtype,
    ) -> Tensor:  # [N, D]
        u_mm = u_flat.to(compute_dtype)
        w1_mm = self.w1.to(compute_dtype)
        w2_mm = self.w2.to(compute_dtype)

        flat_experts = top_indices.reshape(-1)  # [M]
        flat_gates = gates.reshape(-1).to(compute_dtype)  # [M]

        perm = flat_experts.argsort()  # [M]
        sorted_experts = flat_experts.index_select(0, perm)  # [M]
        sorted_gates = flat_gates.index_select(0, perm)  # [M]
        token_ids = perm.div(self.top_k, rounding_mode="floor")  # [M]
        x_perm = u_mm.index_select(0, token_ids)  # [M, D]

        counts = flat_experts.new_zeros(
            self.num_routed_experts,
            dtype=torch.int32,
        )
        counts.scatter_add_(
            0,
            flat_experts,
            torch.ones_like(flat_experts, dtype=torch.int32),
        )
        offs = counts.cumsum(0, dtype=torch.int32)  # [E]

        h = cast(Tensor, _GroupedLinear.apply(x_perm, w1_mm, offs))  # [M, H]
        if self.b1 is not None:
            h = h + self.b1.to(compute_dtype).index_select(0, sorted_experts)
        h = F.gelu(h)

        y_perm = cast(Tensor, _GroupedLinear.apply(h, w2_mm, offs))  # [M, D]
        if self.b2 is not None:
            y_perm = y_perm + self.b2.to(compute_dtype).index_select(
                0, sorted_experts
            )
        y_perm = y_perm * sorted_gates.unsqueeze(-1)

        routed_out = u_mm.new_zeros((u_mm.size(0), self.channels))
        routed_out.index_add_(0, token_ids, y_perm)
        return routed_out

    def _forward_chunked_fallback(
        self,
        u_flat: Tensor,  # [N, D]
        top_indices: Tensor,  # [N, k]
        gates: Tensor,  # [N, k]
    ) -> Tensor:  # [N, D]
        w1_flat = self.w1.flatten(0, 1)  # [E * H, D]
        b1_flat = None if self.b1 is None else self.b1.flatten()  # [E * H]
        w2_flat = self.w2.permute(1, 0, 2).reshape(
            self.channels,
            self.num_routed_experts * self.hidden_channels,
        )  # [D, E * H]
        b2_t = None if self.b2 is None else self.b2.transpose(0, 1)  # [D, E]

        num_tokens = u_flat.size(0)
        chunks: list[Tensor] = []
        for start in range(0, num_tokens, _FALLBACK_CHUNK_TOKENS):
            end = min(start + _FALLBACK_CHUNK_TOKENS, num_tokens)
            u_chunk = u_flat[start:end]  # [C_n, D]
            idx_chunk = top_indices[start:end]  # [C_n, k]
            gates_chunk = gates[start:end].to(u_chunk.dtype)  # [C_n, k]

            weights = u_chunk.new_zeros(
                (u_chunk.size(0), self.num_routed_experts)
            ).scatter_(1, idx_chunk, gates_chunk)  # [C_n, E]

            h = F.gelu(F.linear(u_chunk, w1_flat, b1_flat)).view(
                u_chunk.size(0),
                self.num_routed_experts,
                self.hidden_channels,
            )  # [C_n, E, H]
            h_weighted = (h * weights.unsqueeze(-1).to(h.dtype)).reshape(
                u_chunk.size(0),
                self.num_routed_experts * self.hidden_channels,
            )  # [C_n, E * H]

            y_chunk = F.linear(h_weighted, w2_flat)  # [C_n, D]
            if b2_t is not None:
                y_chunk = y_chunk + F.linear(weights, b2_t)
            chunks.append(y_chunk)

        if len(chunks) == 1:
            return chunks[0]
        return torch.cat(chunks, dim=0)

    def forward(
        self,
        x: Tensor,  # [..., D]
        *,
        token_mask: Tensor | None = None,  # [...]
    ) -> Tensor:  # [..., D]
        """Evaluate the pre-norm shared + top-k routed Mixture-of-Experts MLP.

        Args:
            x: Input representations of shape ``[..., channels]``.
            token_mask: Optional boolean mask of shape ``[...]`` selecting
                supervised tokens to record in ``router._step_load``.

        Returns:
            Output tensor of shape ``[..., channels]``.
        """
        u = self.norm(x)
        top_indices, gates = self.router(u, token_mask=token_mask)
        u_flat = u.reshape(-1, self.channels)  # [N, D]

        if u_flat.size(0) == 0:
            shared_out = self.shared_expert(u_flat)
            if torch.is_grad_enabled():
                zero = (self.w1.sum() + self.w2.sum() + gates.sum()) * 0.0
                if self.b1 is not None and self.b2 is not None:
                    zero = zero + (self.b1.sum() + self.b2.sum()) * 0.0
                routed_out = u_flat.new_zeros((0, self.channels)) + zero.to(
                    shared_out.dtype
                )
            else:
                routed_out = shared_out.new_zeros((0, self.channels))
            return (shared_out + routed_out).view_as(x)

        shared_out = self.shared_expert(u_flat)  # [N, D]
        flat_indices = top_indices.reshape(-1, self.top_k)  # [N, k]
        flat_gates = gates.reshape(-1, self.top_k)  # [N, k]

        compute_dtype = (
            torch.get_autocast_dtype("cuda")
            if u_flat.is_cuda and torch.is_autocast_enabled("cuda")
            else u_flat.dtype
        )
        if _can_use_grouped_mm(u_flat, compute_dtype):
            routed_out = self._forward_grouped_mm(
                u_flat,
                flat_indices,
                flat_gates,
                compute_dtype,
            )
        else:
            routed_out = self._forward_chunked_fallback(
                u_flat,
                flat_indices,
                flat_gates,
            )

        if self.training:
            with torch.no_grad():
                self._last_shared_rms.copy_(
                    shared_out.detach().float().pow(2).mean().sqrt()
                )
                self._last_routed_rms.copy_(
                    routed_out.detach().float().pow(2).mean().sqrt()
                )

        out = shared_out + routed_out.to(shared_out.dtype)
        return out.view_as(x).to(x.dtype)

    @torch.no_grad()
    def last_metrics(self, *, counts: Tensor | None = None) -> RouterMetrics:
        """Compute per-layer routing telemetry at a logging boundary.

        Args:
            counts: Optional pre-reduced expert assignment counts of shape
                ``[num_routed_experts]``. Defaults to ``router._step_load``.

        Returns:
            Populated :class:`RouterMetrics` snapshot.
        """
        raw_counts = (
            self.router._step_load
            if counts is None
            else counts.to(device=self.router._step_load.device)
        )
        if raw_counts.shape != (self.num_routed_experts,):
            raise ValueError(
                f"'counts' must have shape ({self.num_routed_experts},) "
                f"(got {tuple(raw_counts.shape)})"
            )

        counts_cpu = raw_counts.detach().float().cpu()
        bias_cpu = self.router.expert_bias.detach().float().cpu()
        shared_rms = float(self._last_shared_rms.detach().cpu().item())
        routed_rms = float(self._last_routed_rms.detach().cpu().item())

        total = float(counts_cpu.sum().item())
        if total <= 0.0:
            load_fractions = torch.zeros_like(counts_cpu)
            normalized_entropy = 0.0
            max_over_mean_load = 0.0
            active_experts = 0
        else:
            load_fractions = counts_cpu / total
            if self.num_routed_experts == 1:
                normalized_entropy = 1.0
            else:
                pos = load_fractions > 0.0
                probs = load_fractions[pos]
                entropy = -float((probs * probs.log()).sum().item())
                normalized_entropy = min(
                    max(entropy / math.log(self.num_routed_experts), 0.0),
                    1.0,
                )
            mean_load = total / self.num_routed_experts
            max_over_mean_load = float(counts_cpu.max().item()) / mean_load
            active_experts = int((counts_cpu > 0.0).sum().item())

        return RouterMetrics(
            load_fractions=load_fractions,
            normalized_entropy=normalized_entropy,
            max_over_mean_load=max_over_mean_load,
            active_experts=active_experts,
            bias_min=float(bias_cpu.min().item()),
            bias_max=float(bias_cpu.max().item()),
            routed_to_shared_rms=routed_rms / max(shared_rms, 1e-12),
        )


def upcycle_mlp_to_moe(
    mlp: Sequential,
    *,
    num_routed_experts: int = 8,
    top_k: int = 2,
    routed_init_scale: float = 0.5,
    noise_std: float = 0.01,
    router_init_std: float = 0.01,
    generator: torch.Generator | None = None,
) -> MoEMLP:
    """Convert a Kumo ``Sequential(RMSNorm, Linear, GELU, Linear)`` to MoEMLP.

    Hoists ``mlp[0]`` into ``moe.norm``, duplicates ``mlp[1..3]`` across the
    shared expert and all ``num_routed_experts`` routed experts, scales
    ``down_proj`` by ``(1 - routed_init_scale)`` on the shared expert and
    ``routed_init_scale`` on the routed experts so ``noise_std=0.0`` preserves
    step-0 outputs identically, and injects relative RMS Gaussian noise into
    routed ``w1`` and ``w2`` weights only.

    Args:
        mlp: Source 4-element ``Sequential(RMSNorm, Linear, GELU, Linear)``.
        num_routed_experts: Number of routed experts ``E``.
        top_k: Active routed experts ``k`` per token.
        routed_init_scale: Fraction of ``down_proj`` allocated to routed
            experts at initialization (must lie in ``[0, 1]``).
        noise_std: Relative RMS Gaussian noise multiplier applied to routed
            ``w1`` and ``w2`` weights (``0.0`` disables noise).
        router_init_std: Standard deviation for router weight initialization.
        generator: Optional random generator for deterministic router and
            expert perturbation sampling.

    Returns:
        Initialized :class:`MoEMLP` on the same device and dtype as ``mlp``.
    """
    if not isinstance(mlp, Sequential) or len(mlp) != 4:
        raise TypeError(
            "'mlp' must be a 4-layer Sequential(RMSNorm, Linear, GELU, Linear)"
        )
    norm_pre, fc1, act, fc2 = mlp[0], mlp[1], mlp[2], mlp[3]
    if (
        not isinstance(norm_pre, torch.nn.RMSNorm)
        or not isinstance(fc1, Linear)
        or not isinstance(act, GELU)
        or not isinstance(fc2, Linear)
    ):
        raise TypeError(
            "'mlp' must contain (RMSNorm, Linear, GELU, Linear) "
            f"(got {[type(module).__name__ for module in mlp]})"
        )
    if (
        fc1.in_features != fc2.out_features
        or fc1.out_features != fc2.in_features
    ):
        raise ValueError(
            "Incompatible Linear dimensions in 'mlp': "
            f"fc1=({fc1.in_features} -> {fc1.out_features}), "
            f"fc2=({fc2.in_features} -> {fc2.out_features})"
        )
    if (fc1.bias is None) != (fc2.bias is None):
        raise ValueError("'fc1' and 'fc2' must agree on whether bias is used")
    if not (0.0 <= routed_init_scale <= 1.0):
        raise ValueError(
            f"'routed_init_scale' must be in [0, 1] (got {routed_init_scale})"
        )
    if noise_std < 0.0:
        raise ValueError(f"'noise_std' must be non-negative (got {noise_std})")

    channels = fc1.in_features
    hidden_channels = fc1.out_features
    has_bias = fc1.bias is not None
    device = fc1.weight.device
    dtype = fc1.weight.dtype

    moe = MoEMLP(
        channels=channels,
        hidden_channels=hidden_channels,
        num_routed_experts=num_routed_experts,
        top_k=top_k,
        router_init_std=router_init_std,
        bias=has_bias,
        device=device,
        dtype=dtype,
    )

    with torch.no_grad():
        moe.norm.eps = norm_pre.eps
        if norm_pre.weight is not None and moe.norm.weight is not None:
            moe.norm.weight.copy_(norm_pre.weight)

        if generator is not None:
            router_weights = torch.randn(
                moe.router.proj.weight.shape,
                generator=generator,
                device=generator.device,
                dtype=torch.float32,
            ).mul_(router_init_std)
            moe.router.proj.weight.copy_(
                router_weights.to(
                    device=moe.router.proj.weight.device,
                    dtype=moe.router.proj.weight.dtype,
                )
            )

        shared_scale = 1.0 - routed_init_scale
        shared_fc1 = cast(Linear, moe.shared_expert[0])
        shared_fc2 = cast(Linear, moe.shared_expert[2])
        shared_fc1.weight.copy_(fc1.weight)
        shared_fc2.weight.copy_(fc2.weight * shared_scale)
        if has_bias:
            assert fc1.bias is not None
            assert fc2.bias is not None
            assert shared_fc1.bias is not None
            assert shared_fc2.bias is not None
            shared_fc1.bias.copy_(fc1.bias)
            shared_fc2.bias.copy_(fc2.bias * shared_scale)

        moe.w1.copy_(fc1.weight.unsqueeze(0).expand_as(moe.w1))
        moe.w2.copy_(
            (fc2.weight * routed_init_scale).unsqueeze(0).expand_as(moe.w2)
        )
        if has_bias:
            assert fc1.bias is not None
            assert fc2.bias is not None
            assert moe.b1 is not None
            assert moe.b2 is not None
            moe.b1.copy_(fc1.bias.unsqueeze(0).expand_as(moe.b1))
            moe.b2.copy_(
                (fc2.bias * routed_init_scale).unsqueeze(0).expand_as(moe.b2)
            )

        if noise_std > 0.0:
            gen_device = device if generator is None else generator.device
            for param in (moe.w1, moe.w2):
                rms = (
                    param.float()
                    .pow(2)
                    .mean(dim=(-2, -1), keepdim=True)
                    .sqrt()
                )
                eps = torch.randn(
                    param.shape,
                    generator=generator,
                    device=gen_device,
                    dtype=torch.float32,
                ).to(device=param.device)
                perturbed = param.float() + noise_std * rms * eps
                param.copy_(perturbed.to(dtype=param.dtype))

    return moe
