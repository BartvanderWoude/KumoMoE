# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sparse Mixture-of-Experts variant of Kumo Tabular and upcycling helpers."""

from __future__ import annotations

import copy
import math
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, cast, overload

import torch
from torch import Tensor
from torch.nn import (
    GELU,
    Embedding,
    Identity,
    Linear,
    ModuleDict,
    ModuleList,
    Sequential,
)

from sdm import Task, TaskLike
from sdm._attention.backends import AttentionBackend, _per_group
from sdm._attention.kv_cache import KVCacheEntry, QuantizedTensor
from sdm.cache import Cache
from sdm.models import ECOC, ICLModel
from sdm.models.kumo.tabular.block import KumoTabularTransformerBlock
from sdm.models.kumo.tabular.icl import ICLBlock, _clone
from sdm.models.kumo.tabular.model import (
    MODEL_KWARGS,
    KumoTabular,
    _KumoTabular,
)
from sdm.models.kumo.tabular.row_embedding import RowEmbedding
from sdm.nn import (
    LogScale,
    MoEMLP,
    QueryScaling,
    RMSNorm,
    RotaryEmbedding,
    TransformerBlock,
    upcycle_mlp_to_moe,
)
from sdm.nn.attention import (
    _batch_chunks,
    _batch_shape,
    _chunk,
    _new_entry_like,
)

DEFAULT_MOE_LAYERS: tuple[int, ...] = (8, 9, 10, 11)


def _normalize_moe_layers(
    moe_layers: Sequence[int],
    num_icl_layers: int,
) -> tuple[int, ...]:
    """Return sorted unique MoE layer indices validated against layer count."""
    normalized = tuple(sorted(set(moe_layers)))
    if not normalized:
        raise ValueError("'moe_layers' must not be empty")
    for idx in normalized:
        if not (0 <= idx < num_icl_layers):
            raise ValueError(
                f"'moe_layers' index {idx} is out of range for "
                f"num_icl_layers={num_icl_layers}"
            )
    return normalized


def _normalize_state_dict(payload: Mapping[str, Any]) -> dict[str, Tensor]:
    """Extract and remap a Kumo Tabular state dict from a checkpoint object."""
    raw = payload.get("model")
    source = raw if isinstance(raw, Mapping) else payload
    state: dict[str, Tensor] = dict(cast(Mapping[str, Tensor], source))

    if state and all(key.startswith("module.") for key in state):
        state = {
            key.removeprefix("module."): value for key, value in state.items()
        }

    state = {
        key.replace(".sdpa.query_scaling.", ".query_scaling."): value
        for key, value in state.items()
    }

    for key in [key for key in state if key.endswith(".0.inv_freq")]:
        prefix = key.split("row_blocks.")[0]
        state[f"{prefix}rope.inv_freq"] = state.pop(key)

    for bias_key in [key for key in state if key.endswith(".y_emb.bias")]:
        prefix = bias_key.removesuffix(".bias")
        weight_key = f"{prefix}.weight"
        bias = state.pop(bias_key)
        if weight_key in state:
            state[weight_key] = state[weight_key].T.contiguous() + bias

    return state


def _infer_task_from_checkpoint(
    payload: Mapping[str, Any],
    state_dict: Mapping[str, Tensor],
) -> Task:
    """Resolve ``Task`` from checkpoint metadata or target embedding keys."""
    if "task" in payload:
        return Task(payload["task"])
    if (
        "icl_block.y_emb.weight" in state_dict
        or "row_embedding.y_emb.weight" in state_dict
    ):
        return Task.classification
    if (
        "icl_block.y_lin.weight" in state_dict
        or "row_embedding.y_lin.weight" in state_dict
    ):
        return Task.regression
    raise ValueError(
        "Cannot infer 'task' from checkpoint; pass 'task' explicitly or "
        "include 'task' in checkpoint metadata"
    )


def _load_checkpoint_file(
    path: Path | str,
    device: torch.device | str | None,
) -> Mapping[str, Any]:
    """Load a ``.pt`` checkpoint file onto ``device``."""
    target_device = (
        torch.get_default_device() if device is None else torch.device(device)
    )
    loaded = torch.load(
        Path(path),
        map_location=target_device,
        weights_only=True,
    )
    if not isinstance(loaded, Mapping):
        raise TypeError(
            f"Expected checkpoint at {str(path)!r} to be a mapping, got "
            f"{type(loaded).__name__}"
        )
    return loaded


class KumoTabularMoEBlock(KumoTabularTransformerBlock):
    """Kumo Tabular transformer block whose MLP is an :class:`~sdm.nn.MoEMLP`.

    Args:
        channels: Number of input and output feature channels.
        num_heads: Number of query and key/value attention heads.
        query_scaling: Optional query scaling module before SDPA.
        num_routed_experts: Number of routed experts ``E`` in the MoE MLP.
        top_k: Number of active routed experts ``k`` per token.
        router_init_std: Standard deviation for router projection init.
        attention_backend: Attention backend instance or registered name.
        device: Target device for parameters and buffers.
        dtype: Optional parameter dtype.
    """

    mlp: MoEMLP

    def __init__(
        self,
        channels: int,
        num_heads: int,
        query_scaling: QueryScaling | None,
        *,
        num_routed_experts: int = 8,
        top_k: int = 2,
        router_init_std: float = 0.01,
        attention_backend: str | AttentionBackend = "torch",
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        factory_kwargs: dict[str, Any] = {"device": device, "dtype": dtype}
        mlp = MoEMLP(
            channels=channels,
            hidden_channels=2 * channels,
            num_routed_experts=num_routed_experts,
            top_k=top_k,
            router_init_std=router_init_std,
            device=device,
            dtype=dtype,
        )
        shared_down = cast(Linear, mlp.shared_expert[2])
        torch.nn.init.zeros_(shared_down.weight)
        if shared_down.bias is not None:
            torch.nn.init.zeros_(shared_down.bias)
        torch.nn.init.zeros_(mlp.w2)
        if mlp.b2 is not None:
            torch.nn.init.zeros_(mlp.b2)

        TransformerBlock.__init__(
            self,
            channels=channels,
            num_query_heads=num_heads,
            mlp=mlp,
            query_norm=RMSNorm(channels, **factory_kwargs),
            key_value_norm=RMSNorm(channels, **factory_kwargs),
            query_transform=RMSNorm(
                channels // num_heads,
                eps=1e-6,
                elementwise_affine=False,
                **factory_kwargs,
            ),
            key_transform=RMSNorm(
                channels // num_heads,
                eps=1e-6,
                elementwise_affine=False,
                **factory_kwargs,
            ),
            query_scaling=query_scaling,
            attention_backend=attention_backend,
            **factory_kwargs,
        )

    @classmethod
    def _from_dense_block(
        cls,
        block: KumoTabularTransformerBlock,
        mlp: MoEMLP,
    ) -> KumoTabularMoEBlock:
        """Construct an MoE block sharing copied attention/norm submodules."""
        moe_block = cls.__new__(cls)
        torch.nn.Module.__init__(moe_block)
        moe_block.mlp = mlp
        moe_block.query_norm = copy.deepcopy(block.query_norm)
        moe_block.key_value_norm = copy.deepcopy(block.key_value_norm)
        moe_block.post_attn_norm = copy.deepcopy(block.post_attn_norm)
        moe_block.attn = copy.deepcopy(block.attn)
        moe_block.train(block.training)
        return moe_block

    @overload
    def forward(
        self,
        query: Tensor,
        key_value: Tensor | KVCacheEntry | None = None,
        seqused_key_value: Tensor | None = None,
        attn_mask: Tensor | None = None,
        query_rotation: tuple[Tensor, Tensor] | None = None,
        key_rotation: tuple[Tensor, Tensor] | None = None,
        *,
        is_causal: bool = False,
        return_key_value: Literal[False] = False,
        batch_size_limit: int | Literal["auto"] | None = None,
        out: Tensor | None = None,
        token_mask: Tensor | None = None,
    ) -> Tensor: ...

    @overload
    def forward(
        self,
        query: Tensor,
        key_value: Tensor | KVCacheEntry | None = None,
        seqused_key_value: Tensor | None = None,
        attn_mask: Tensor | None = None,
        query_rotation: tuple[Tensor, Tensor] | None = None,
        key_rotation: tuple[Tensor, Tensor] | None = None,
        *,
        is_causal: bool = False,
        return_key_value: Literal[True, "temporary"],
        batch_size_limit: int | Literal["auto"] | None = None,
        out: Tensor | None = None,
        token_mask: Tensor | None = None,
    ) -> tuple[Tensor, KVCacheEntry]: ...

    @overload
    def forward(
        self,
        query: Tensor,
        key_value: Tensor | KVCacheEntry | None = None,
        seqused_key_value: Tensor | None = None,
        attn_mask: Tensor | None = None,
        query_rotation: tuple[Tensor, Tensor] | None = None,
        key_rotation: tuple[Tensor, Tensor] | None = None,
        *,
        is_causal: bool = False,
        return_key_value: bool | Literal["temporary"],
        batch_size_limit: int | Literal["auto"] | None = None,
        out: Tensor | None = None,
        token_mask: Tensor | None = None,
    ) -> Tensor | tuple[Tensor, KVCacheEntry]: ...

    def forward(
        self,
        query: Tensor,  # [..., Q, C]
        key_value: Tensor | KVCacheEntry | None = None,  # [..., KV, C]
        seqused_key_value: Tensor | None = None,  # [...]
        attn_mask: Tensor | None = None,  # [..., Hq, Q, KV]
        query_rotation: tuple[Tensor, Tensor] | None = None,
        key_rotation: tuple[Tensor, Tensor] | None = None,
        *,
        is_causal: bool = False,
        return_key_value: bool | Literal["temporary"] = False,
        batch_size_limit: int | Literal["auto"] | None = None,
        out: Tensor | None = None,
        token_mask: Tensor | None = None,
    ) -> Tensor | tuple[Tensor, KVCacheEntry]:  # [..., Q, C]
        """Evaluate attention and the Mixture-of-Experts feedforward residual.

        Args:
            query: Query tensor of shape ``[..., Q, C]``.
            key_value: Optional key/value tensor ``[..., KV, C]`` or cached
                :class:`~sdm._attention.kv_cache.KVCacheEntry`.
            seqused_key_value: Optional ``int32`` valid key/value lengths.
            attn_mask: Optional attention mask ``[..., Hq, Q, KV]``.
            query_rotation: Optional rotary cosines and sines for queries.
            key_rotation: Optional rotary cosines and sines for keys.
            is_causal: Whether to apply causal masking in attention.
            return_key_value: Whether to return key/value projections alongside
                the output tensor.
            batch_size_limit: Optional maximum batch chunk size for inference.
            out: Optional preallocated output buffer when gradients are off.
            token_mask: Optional boolean mask ``[..., Q]`` selecting supervised
                query tokens for router load counting during training.

        Returns:
            Output tensor ``[..., Q, C]``, or ``(output, kv_cache_entry)`` when
            ``return_key_value`` is truthy.
        """
        if isinstance(key_value, KVCacheEntry):
            key_rotation = None

        if out is not None and torch.is_grad_enabled():
            raise RuntimeError(
                "'out' is only supported when gradients are disabled"
            )
        if return_key_value and isinstance(key_value, KVCacheEntry):
            raise ValueError(
                "'return_key_value=True' is not supported when 'key_value' is "
                "already cached"
            )

        if torch.is_grad_enabled() or (
            not isinstance(batch_size_limit, int)
            and torch.compiler.is_dynamo_compiling()
        ):
            return self._forward_moe(
                query=query,
                key_value=key_value,
                seqused_key_value=seqused_key_value,
                attn_mask=attn_mask,
                query_rotation=query_rotation,
                key_rotation=key_rotation,
                is_causal=is_causal,
                return_key_value=return_key_value,
                out=out,
                token_mask=token_mask,
            )

        if batch_size_limit == "auto":
            key_value_length: int | None = None
            if isinstance(key_value, Tensor):
                key_value_length = key_value.size(-2)
            elif isinstance(key_value, KVCacheEntry):
                key_value_length = key_value.key.size(-3)

            batch_size_limit = self.auto_batch_size_limit(
                device=query.device,
                element_size=torch.get_autocast_dtype(
                    query.device.type
                ).itemsize
                if torch.is_autocast_enabled(query.device.type)
                else query.element_size(),
                query_length=query.size(-2),
                key_value_length=key_value_length,
            )

        batch_shape = _batch_shape(
            query=query,
            key_value=key_value,
            seqused_key_value=seqused_key_value,
            attn_mask=attn_mask,
            query_rotation=query_rotation,
            key_rotation=key_rotation,
        )
        if token_mask is not None:
            batch_shape = torch.broadcast_shapes(
                batch_shape,
                token_mask.size()[:-1],
            )
        batch_size = math.prod(batch_shape)
        batch_size_limit = batch_size_limit or batch_size

        disable_chunking = False
        if batch_size <= batch_size_limit or query.size(-2) == 0:
            disable_chunking = True
        if return_key_value:
            assert not isinstance(key_value, KVCacheEntry)
            if batch_shape != (
                query.size()[:-2]
                if key_value is None
                else key_value.size()[:-2]
            ):
                disable_chunking = True

        if disable_chunking:
            return self._forward_moe(
                query=query,
                key_value=key_value,
                seqused_key_value=seqused_key_value,
                attn_mask=attn_mask,
                query_rotation=query_rotation,
                key_rotation=key_rotation,
                is_causal=is_causal,
                return_key_value=return_key_value,
                out=out,
                token_mask=token_mask,
            )

        entries: KVCacheEntry | None = None
        for index in _batch_chunks(batch_shape, batch_size_limit):
            result = self._forward_moe(
                query=_chunk(query, batch_shape, 2, index),
                key_value=_chunk(key_value, batch_shape, 2, index),
                seqused_key_value=_chunk(
                    seqused_key_value, batch_shape, 0, index
                ),
                attn_mask=_chunk(attn_mask, batch_shape, 3, index),
                query_rotation=query_rotation
                if query_rotation is None or query_rotation[0].dim() == 3
                else (
                    _chunk(query_rotation[0], batch_shape, 3, index),
                    _chunk(query_rotation[1], batch_shape, 3, index),
                ),
                key_rotation=key_rotation
                if key_rotation is None or key_rotation[0].dim() == 3
                else (
                    _chunk(key_rotation[0], batch_shape, 3, index),
                    _chunk(key_rotation[1], batch_shape, 3, index),
                ),
                is_causal=is_causal,
                return_key_value=return_key_value,
                out=None if out is None else out[index],
                token_mask=_chunk(token_mask, batch_shape, 1, index),
            )

            if isinstance(result, tuple):
                chunk, chunk_kv = result
                if entries is None:
                    entries = _new_entry_like(chunk_kv, batch_shape)
                for full, part in zip(
                    entries._tensors(), chunk_kv._tensors(), strict=True
                ):
                    full[index] = part
                del chunk_kv
            else:
                chunk = result

            if out is None:
                out = chunk.new_empty(batch_shape + query.size()[-2:])
                out[index] = chunk

            del chunk, result

        assert out is not None
        if not return_key_value:
            return out

        assert entries is not None
        return out, entries

    def _forward(
        self,
        query: Tensor,  # [..., Q, C]
        key_value: Tensor | KVCacheEntry | None = None,  # [..., KV, C]
        seqused_key_value: Tensor | None = None,  # [...]
        attn_mask: Tensor | None = None,  # [..., Hq, Q, KV]
        query_rotation: tuple[Tensor, Tensor] | None = None,
        key_rotation: tuple[Tensor, Tensor] | None = None,
        *,
        is_causal: bool = False,
        return_key_value: bool | Literal["temporary"] = False,
        out: Tensor | None = None,
    ) -> Tensor | tuple[Tensor, KVCacheEntry]:
        return self._forward_moe(
            query=query,
            key_value=key_value,
            seqused_key_value=seqused_key_value,
            attn_mask=attn_mask,
            query_rotation=query_rotation,
            key_rotation=key_rotation,
            is_causal=is_causal,
            return_key_value=return_key_value,
            out=out,
            token_mask=None,
        )

    def _forward_moe(
        self,
        query: Tensor,  # [..., Q, C]
        key_value: Tensor | KVCacheEntry | None = None,  # [..., KV, C]
        seqused_key_value: Tensor | None = None,  # [...]
        attn_mask: Tensor | None = None,  # [..., Hq, Q, KV]
        query_rotation: tuple[Tensor, Tensor] | None = None,
        key_rotation: tuple[Tensor, Tensor] | None = None,
        *,
        is_causal: bool = False,
        return_key_value: bool | Literal["temporary"] = False,
        out: Tensor | None = None,
        token_mask: Tensor | None = None,
    ) -> Tensor | tuple[Tensor, KVCacheEntry]:  # [..., Q, C]
        if key_value is None and key_rotation is None:
            key_rotation = query_rotation

        if (
            not torch.compiler.is_compiling()
            and not torch.is_grad_enabled()
            and isinstance(key_value, Tensor)
            and isinstance(self.query_norm, (torch.nn.LayerNorm, RMSNorm))
            and self.query_norm.normalized_shape == (query.size(-1),)
            and self.query_norm is self.key_value_norm
            and query.device == key_value.device
            and query.dtype == key_value.dtype
            and query.size()[:-2] == key_value.size()[:-2]
            and query.size(-1) == key_value.size(-1)
            and query.stride() == key_value.stride()
            and query.data_ptr() == key_value.data_ptr()
        ):
            query_length, key_length = query.size(-2), key_value.size(-2)
            source = query if query_length >= key_length else key_value
            source = self.query_norm(source)
            normalized_query = source[..., :query_length, :]
            key_value = source[..., :key_length, :]
        else:
            if self.key_value_norm is None:
                pass
            elif (
                key_value is None
                and self.key_value_norm is not self.query_norm
            ):
                key_value = self.key_value_norm(query)
            elif isinstance(key_value, Tensor):
                key_value = self.key_value_norm(key_value)
            normalized_query = query
            if self.query_norm is not None:
                normalized_query = self.query_norm(query)

        result = self.attn(
            query=normalized_query,
            key_value=key_value,
            seqused_key_value=seqused_key_value,
            attn_mask=attn_mask,
            query_rotation=query_rotation,
            key_rotation=key_rotation,
            is_causal=is_causal,
            return_key_value=return_key_value,
        )
        del key_value, normalized_query

        if return_key_value:
            attn_out, kv = cast(tuple[Tensor, KVCacheEntry], result)
            out_tensor = self._residual_moe(
                query,
                attn_out,
                out=out,
                token_mask=token_mask,
            )
            return out_tensor, kv

        attn_out = cast(Tensor, result)
        return self._residual_moe(
            query,
            attn_out,
            out=out,
            token_mask=token_mask,
        )

    def _residual(
        self,
        query: Tensor,  # [..., Q, C]
        attn_out: Tensor,  # [..., Q, C]
        out: Tensor | None = None,
    ) -> Tensor:  # [..., Q, C]
        return self._residual_moe(query, attn_out, out=out, token_mask=None)

    def _residual_moe(
        self,
        query: Tensor,  # [..., Q, C]
        attn_out: Tensor,  # [..., Q, C]
        out: Tensor | None = None,
        *,
        token_mask: Tensor | None = None,
    ) -> Tensor:  # [..., Q, C]
        if self.post_attn_norm is not None:
            attn_out = self.post_attn_norm(attn_out)

        if out is not None and torch.compiler.is_compiling():
            tmp = (attn_out + query).to(out.dtype)
            flat_mask = None if token_mask is None else token_mask.reshape(-1)
            tmp += self.mlp(
                tmp.flatten(0, -2),
                token_mask=flat_mask,
            ).view_as(tmp)
            out.copy_(tmp)
            return out

        tmp = torch.add(attn_out, query, out=out)
        return torch.add(
            tmp,
            self.mlp(tmp, token_mask=token_mask),
            out=out,
        )

    def peak_bytes_per_example(
        self,
        element_size: int,
        query_length: int,
        key_value_length: int | None = None,
    ) -> int:
        """Estimate peak workspace bytes per example including active experts.

        Args:
            element_size: Byte width of each floating-point element.
            query_length: Number of query tokens per example.
            key_value_length: Optional number of key/value tokens per example.

        Returns:
            Estimated peak workspace bytes per batch element.
        """
        length = max(query_length, key_value_length or 0)
        return (
            (8 + 4 * self.mlp.top_k) * length * element_size * self.attn.q_dim
        )


class _MoEICLBlock(ICLBlock):
    """In-context learning transformer stack with late-layer MoE blocks."""

    def __init__(
        self,
        num_classes: int,
        out_channels: int,
        channels: int,
        num_layers: int,
        num_heads: int,
        num_key_value_heads_for_query: int | None = None,
        *,
        moe_layers: Sequence[int] = DEFAULT_MOE_LAYERS,
        num_routed_experts: int = 8,
        top_k: int = 2,
        router_init_std: float = 0.01,
        attention_backend: str | AttentionBackend = "torch",
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        torch.nn.Module.__init__(self)
        factory_kwargs: dict[str, Any] = {"device": device, "dtype": dtype}
        self.kv_heads = num_key_value_heads_for_query
        self.moe_layers = _normalize_moe_layers(moe_layers, num_layers)
        self._frozen_prefix_layers: int = 0
        moe_layer_set = set(self.moe_layers)

        self.y_emb: torch.nn.Module | None = None
        self.y_lin: torch.nn.Module | None = None
        if num_classes > 0:
            self.y_emb = Embedding(num_classes, channels, **factory_kwargs)
        else:
            self.y_lin = Linear(1, channels, bias=False, **factory_kwargs)

        blocks: list[torch.nn.Module] = []
        for idx in range(num_layers):
            query_scaling = LogScale(num_heads=num_heads, **factory_kwargs)
            if idx in moe_layer_set:
                blocks.append(
                    KumoTabularMoEBlock(
                        channels=channels,
                        num_heads=num_heads,
                        query_scaling=query_scaling,
                        num_routed_experts=num_routed_experts,
                        top_k=top_k,
                        router_init_std=router_init_std,
                        attention_backend=attention_backend,
                        **factory_kwargs,
                    )
                )
            else:
                blocks.append(
                    KumoTabularTransformerBlock(
                        channels=channels,
                        num_heads=num_heads,
                        query_scaling=query_scaling,
                        attention_backend=attention_backend,
                        **factory_kwargs,
                    )
                )
        self.layers = ModuleList(blocks)

        self.norm = RMSNorm(channels, **factory_kwargs)
        self.head = Sequential(
            Linear(channels, 2 * channels, **factory_kwargs),
            GELU(),
            Linear(2 * channels, out_channels, **factory_kwargs),
        )

    @classmethod
    def _from_dense_icl(
        cls,
        icl: ICLBlock,
        *,
        moe_layers: tuple[int, ...],
        num_routed_experts: int,
        top_k: int,
        routed_init_scale: float,
        noise_std: float,
        router_init_std: float,
        generator: torch.Generator | None,
    ) -> _MoEICLBlock:
        """Upcycle selected layers of a dense ``ICLBlock`` into MoE blocks."""
        moe_icl = cls.__new__(cls)
        torch.nn.Module.__init__(moe_icl)
        moe_icl.kv_heads = icl.kv_heads
        moe_icl.moe_layers = moe_layers
        moe_icl._frozen_prefix_layers = 0
        moe_icl.y_emb = copy.deepcopy(icl.y_emb)
        moe_icl.y_lin = copy.deepcopy(icl.y_lin)

        moe_layer_set = set(moe_layers)
        blocks: list[torch.nn.Module] = []
        for idx, layer in enumerate(icl.layers):
            assert isinstance(layer, KumoTabularTransformerBlock)
            if idx in moe_layer_set:
                if not isinstance(layer.mlp, Sequential):
                    raise TypeError(
                        f"Expected dense Sequential MLP at layer {idx}, got "
                        f"{type(layer.mlp).__name__}"
                    )
                moe_mlp = upcycle_mlp_to_moe(
                    layer.mlp,
                    num_routed_experts=num_routed_experts,
                    top_k=top_k,
                    routed_init_scale=routed_init_scale,
                    noise_std=noise_std,
                    router_init_std=router_init_std,
                    generator=generator,
                )
                blocks.append(
                    KumoTabularMoEBlock._from_dense_block(layer, moe_mlp)
                )
            else:
                blocks.append(copy.deepcopy(layer))

        moe_icl.layers = ModuleList(blocks)
        moe_icl.norm = copy.deepcopy(icl.norm)
        moe_icl.head = copy.deepcopy(icl.head)
        moe_icl.train(icl.training)
        return moe_icl

    def _add_target_embedding(
        self,
        x: Tensor,  # [..., R, D]
        y: Tensor,  # [..., R_train]
        context_mask: Tensor | None,  # [..., R]
    ) -> Tensor:
        r_train = y.size(-1)
        if y.numel() > 0:
            if self.y_emb is not None:
                y_emb = self.y_emb(y)  # [..., R_train, D]
            else:
                assert self.y_lin is not None
                y_emb = self.y_lin(y.unsqueeze(-1))  # [..., R_train, D]

            if context_mask is not None:
                y_emb = y_emb.masked_fill(
                    ~context_mask[..., :r_train, None],
                    0,
                )
            x[..., :r_train, :] += y_emb.to(x.dtype)
        return x

    def _forward_layer(
        self,
        *,
        index: int,
        x: Tensor,  # [..., R, D]
        r_train: int,
        cache: Cache | None,
        train_size: Tensor | None,
        context_mask: Tensor | None,  # [..., R]
        grad_enabled: bool,
    ) -> Tensor:
        layer = self.layers[index]
        assert isinstance(layer, KumoTabularTransformerBlock)
        cache_key = f"icl_block.layer{index}"
        last_layer = index == len(self.layers) - 1
        use_inplace_out = not grad_enabled and train_size is None

        if self.kv_heads is None or cache is not None:
            query = (
                x[..., r_train:, :] if last_layer and train_size is None else x
            )
            key_value: Tensor | KVCacheEntry = (
                cast(KVCacheEntry, cache[cache_key])
                if cache is not None and cache.is_replaying
                else x[..., :r_train, :]
            )
            return_kv = cache is not None and cache.is_recording
            out_buf = (
                (x[..., r_train:, :] if last_layer else x)
                if use_inplace_out
                else None
            )

            if isinstance(layer, KumoTabularMoEBlock):
                query_mask = (
                    ~context_mask
                    if last_layer and context_mask is not None
                    else None
                )
                result = layer(
                    query=query,
                    key_value=key_value,
                    seqused_key_value=train_size,
                    return_key_value=return_kv,
                    out=out_buf,
                    token_mask=query_mask,
                )
            else:
                result = layer(
                    query=query,
                    key_value=key_value,
                    seqused_key_value=train_size,
                    return_key_value=return_kv,
                    out=out_buf,
                )

            if cache is not None and cache.is_recording:
                x_train = x[..., :r_train, :]
                x_out, entry = cast(tuple[Tensor, KVCacheEntry], result)
                if last_layer and isinstance(entry.key, QuantizedTensor):
                    entry = entry._replace(
                        query_scale=layer._query_scale(
                            x_train,
                            key_len=r_train
                            if train_size is None
                            else train_size.unsqueeze(-1),
                        )
                    )
                kv_heads = self.kv_heads
                if kv_heads is not None and kv_heads < entry.key.size(-2):
                    entry = (
                        entry._replace(query_scale=None)
                        ._apply_tensor(lambda t: _clone(t[..., :kv_heads, :]))
                        ._replace(query_scale=entry.query_scale)
                    )
                cache._record(cache_key, entry, dims={-3: -4, -2: -3})
                return x_out

            return cast(Tensor, result)

        ctx_query = (
            x
            if train_size is not None
            else x[..., :0, :]
            if last_layer
            else x[..., :r_train, :]
        )
        ctx_out_buf = (
            (x[..., :0, :] if last_layer else x[..., :r_train, :])
            if use_inplace_out
            else None
        )
        if isinstance(layer, KumoTabularMoEBlock):
            ctx_mask: Tensor | None = None
            if context_mask is not None:
                ctx_mask = (
                    torch.zeros_like(context_mask)
                    if last_layer
                    else context_mask
                )
            x_context, entry = layer(
                query=ctx_query,
                key_value=x[..., :r_train, :],
                seqused_key_value=train_size,
                return_key_value="temporary",
                out=ctx_out_buf,
                token_mask=ctx_mask,
            )
        else:
            x_context, entry = layer(
                query=ctx_query,
                key_value=x[..., :r_train, :],
                seqused_key_value=train_size,
                return_key_value="temporary",
                out=ctx_out_buf,
            )

        sliced_kv = KVCacheEntry(
            key=entry.key[..., : self.kv_heads, :].contiguous(),
            value=entry.value[..., : self.kv_heads, :].contiguous(),
        )
        del entry

        qry_input = x if train_size is not None else x[..., r_train:, :]
        qry_out_buf = x[..., r_train:, :] if use_inplace_out else None
        if isinstance(layer, KumoTabularMoEBlock):
            qry_mask = None if context_mask is None else ~context_mask
            x_query = layer(
                query=qry_input,
                key_value=sliced_kv,
                seqused_key_value=train_size,
                out=qry_out_buf,
                token_mask=qry_mask,
            )
        else:
            x_query = layer(
                query=qry_input,
                key_value=sliced_kv,
                seqused_key_value=train_size,
                out=qry_out_buf,
            )

        if context_mask is not None:
            return torch.where(context_mask[..., None], x_context, x_query)
        if last_layer:
            return x_query
        if grad_enabled:
            return torch.cat([x_context, x_query], dim=-2)
        return x

    def forward(
        self,
        x: Tensor,  # [..., R, D]
        y: Tensor,  # [..., R_train]
        *,
        cache: Cache | None = None,
        train_size: Tensor | None = None,
    ) -> Tensor:  # [..., R or R_test, out_channels]
        """Run the in-context transformer stack with optional frozen prefix."""
        r_train = y.size(-1)
        context_mask: Tensor | None = None
        if train_size is not None:
            context_mask = torch.arange(x.size(-2), device=x.device)
            context_mask = context_mask < train_size[..., None]

        grad_enabled = torch.is_grad_enabled()
        prefix = self._frozen_prefix_layers if grad_enabled else 0

        if prefix > 0:
            with torch.no_grad():
                x = x.detach().clone()
                x = self._add_target_embedding(x, y, context_mask)
                for idx in range(prefix):
                    x = self._forward_layer(
                        index=idx,
                        x=x,
                        r_train=r_train,
                        cache=cache,
                        train_size=train_size,
                        context_mask=context_mask,
                        grad_enabled=grad_enabled,
                    )
            x = x.clone()
        else:
            x = self._add_target_embedding(x, y, context_mask)

        for idx in range(prefix, len(self.layers)):
            x = self._forward_layer(
                index=idx,
                x=x,
                r_train=r_train,
                cache=cache,
                train_size=train_size,
                context_mask=context_mask,
                grad_enabled=grad_enabled,
            )

        return self.head(self.norm(x))


class _KumoTabularMoE(_KumoTabular):
    """Per-task Kumo Tabular neural network with sparse MoE ICL layers."""

    icl_block: _MoEICLBlock

    def __init__(
        self,
        num_classes: int,
        num_quantiles: int,
        *,
        moe_layers: Sequence[int] = DEFAULT_MOE_LAYERS,
        num_routed_experts: int = 8,
        top_k: int = 2,
        router_init_std: float = 0.01,
        cell_channels: int = 128,
        num_embedding_layers: int = 4,
        num_embedding_heads: int = 4,
        num_inducing_points: int = 128,
        group_size: int = 3,
        num_frequencies: int = 32,
        num_readout_tokens: int = 4,
        icl_channels: int = 512,
        num_icl_layers: int = 12,
        num_icl_heads: int = 8,
        num_icl_key_value_heads_for_query: int | None = None,
        attention_backend: str
        | AttentionBackend
        | Mapping[str, str | AttentionBackend] = "torch",
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        torch.nn.Module.__init__(self)
        normalized_moe_layers = _normalize_moe_layers(
            moe_layers,
            num_icl_layers,
        )
        factory_kwargs: dict[str, Any] = {"device": device, "dtype": dtype}
        backend: dict[str, str | AttentionBackend] = _per_group(
            value=attention_backend,
            groups=KumoTabular.attention_groups,
            default="torch",
        )

        self.moe_layers = normalized_moe_layers
        self.num_routed_experts = num_routed_experts
        self.top_k = top_k
        self._row_prefix_frozen: bool = False

        self.row_embedding = RowEmbedding(
            num_classes=num_classes,
            channels=cell_channels,
            num_layers=num_embedding_layers,
            num_heads=num_embedding_heads,
            group_size=group_size,
            num_frequencies=num_frequencies,
            num_inducing_points=num_inducing_points,
            num_readout_tokens=num_readout_tokens,
            attention_backend=backend["row_embedding"],
            **factory_kwargs,
        )
        if cell_channels * num_readout_tokens != icl_channels:
            self.row_project: torch.nn.Module = Linear(
                cell_channels * num_readout_tokens,
                icl_channels,
                **factory_kwargs,
            )
        else:
            self.row_project = Identity()

        self.icl_block = _MoEICLBlock(
            num_classes=num_classes,
            out_channels=num_classes or num_quantiles,
            channels=icl_channels,
            num_layers=num_icl_layers,
            num_heads=num_icl_heads,
            num_key_value_heads_for_query=num_icl_key_value_heads_for_query,
            moe_layers=normalized_moe_layers,
            num_routed_experts=num_routed_experts,
            top_k=top_k,
            router_init_std=router_init_std,
            attention_backend=backend["icl"],
            **factory_kwargs,
        )

    def _refresh_frozen_prefix(self) -> None:
        """Recompute frozen prefix flags from parameter ``requires_grad``."""
        row_trainable = any(
            param.requires_grad for param in self.row_embedding.parameters()
        ) or any(
            param.requires_grad for param in self.row_project.parameters()
        )
        self._row_prefix_frozen = not row_trainable

        if row_trainable:
            self.icl_block._frozen_prefix_layers = 0
            return

        first_moe = self.moe_layers[0]
        target_emb_trainable = (
            self.icl_block.y_emb is not None
            and any(
                param.requires_grad
                for param in self.icl_block.y_emb.parameters()
            )
        ) or (
            self.icl_block.y_lin is not None
            and any(
                param.requires_grad
                for param in self.icl_block.y_lin.parameters()
            )
        )
        prefix_layers_trainable = any(
            param.requires_grad
            for idx in range(first_moe)
            for param in self.icl_block.layers[idx].parameters()
        )
        if target_emb_trainable or prefix_layers_trainable:
            self.icl_block._frozen_prefix_layers = 0
        else:
            self.icl_block._frozen_prefix_layers = first_moe

    def set_train_scope(
        self,
        scope: Literal["moe_only", "moe_and_upper", "full"],
    ) -> None:
        """Configure parameter ``requires_grad`` flags and frozen prefix depth.

        Args:
            scope: Trainable parameter scope:
                ``"moe_only"`` trains only the :class:`~sdm.nn.MoEMLP` modules;
                ``"moe_and_upper"`` freezes everything before
                ``min(moe_layers)`` and trains ``layers[min(moe_layers):]``,
                ``icl_block.norm``, and ``icl_block.head``; ``"full"`` trains
                all parameters except rotary ``inv_freq``.
        """
        if scope == "moe_only":
            self.requires_grad_(False)
            for _, moe in self.iter_moe_modules():
                moe.requires_grad_(True)
        elif scope == "moe_and_upper":
            self.requires_grad_(False)
            first_moe = self.moe_layers[0]
            for idx in range(first_moe, len(self.icl_block.layers)):
                self.icl_block.layers[idx].requires_grad_(True)
            self.icl_block.norm.requires_grad_(True)
            self.icl_block.head.requires_grad_(True)
        elif scope == "full":
            self.requires_grad_(True)
            for module in self.modules():
                if isinstance(module, RotaryEmbedding):
                    module.inv_freq.requires_grad_(False)
        else:
            raise ValueError(
                f"Unsupported train scope {scope!r}; expected 'moe_only', "
                "'moe_and_upper', or 'full'"
            )
        self._refresh_frozen_prefix()

    def iter_moe_modules(self) -> Iterator[tuple[int, MoEMLP]]:
        """Yield ``(layer_idx, moe_mlp)`` pairs in ascending layer order."""
        for idx in self.moe_layers:
            block = self.icl_block.layers[idx]
            assert isinstance(block, KumoTabularMoEBlock)
            yield idx, block.mlp

    def forward_train(
        self,
        x: Tensor,  # [..., R, C]
        y: Tensor,  # [..., R_train]
        categorical_mask: Tensor,  # [..., C]
        *,
        num_columns: Tensor | None = None,  # [...]
        train_size: Tensor | None = None,  # [...], int32 lengths in padded y
    ) -> Tensor:  # [..., R or R_test, num_classes or num_quantiles]
        """Run training forward pass skipping gradients on frozen prefix."""
        if self._row_prefix_frozen and torch.is_grad_enabled():
            with torch.no_grad():
                x = self.row_embedding(
                    x=x,
                    y=y,
                    categorical_mask=categorical_mask,
                    num_columns=num_columns,
                    train_size=train_size,
                )
                x = self.row_project(x)
            x = x.clone()
        else:
            x = self.row_embedding(
                x=x,
                y=y,
                categorical_mask=categorical_mask,
                num_columns=num_columns,
                train_size=train_size,
            )
            x = self.row_project(x)
        return self.icl_block(x=x, y=y, train_size=train_size)


def upcycle_kumo_network(
    network: _KumoTabular,
    *,
    moe_layers: Sequence[int] = DEFAULT_MOE_LAYERS,
    num_routed_experts: int = 8,
    top_k: int = 2,
    routed_init_scale: float = 0.5,
    noise_std: float = 0.01,
    router_init_std: float = 0.01,
    generator: torch.Generator | None = None,
) -> _KumoTabularMoE:
    """Upcycle a dense ``_KumoTabular`` module into ``_KumoTabularMoE``.

    Args:
        network: Source dense ``_KumoTabular`` module (left unmodified).
        moe_layers: Indices of ``ICLBlock`` layers to replace with MoE blocks.
        num_routed_experts: Number of routed experts ``E`` per MoE layer.
        top_k: Number of active routed experts ``k`` per token.
        routed_init_scale: Fraction of ``down_proj`` allocated to routed
            experts at initialization (``1 - scale`` allocated to shared).
        noise_std: Relative RMS Gaussian noise multiplier applied to routed
            ``w1`` and ``w2`` weights (``0.0`` gives exact dense parity).
        router_init_std: Standard deviation for router projection init.
        generator: Optional random generator for deterministic upcycling.

    Returns:
        Upcycled :class:`_KumoTabularMoE` on the same device and dtype as
        ``network``.
    """
    if not isinstance(network, _KumoTabular) or isinstance(
        network, _KumoTabularMoE
    ):
        raise TypeError(
            "Expected a dense '_KumoTabular' instance, got "
            f"{type(network).__name__}"
        )

    normalized_moe_layers = _normalize_moe_layers(
        moe_layers,
        len(network.icl_block.layers),
    )

    moe_net = _KumoTabularMoE.__new__(_KumoTabularMoE)
    torch.nn.Module.__init__(moe_net)
    moe_net.moe_layers = normalized_moe_layers
    moe_net.num_routed_experts = num_routed_experts
    moe_net.top_k = top_k
    moe_net._row_prefix_frozen = False
    moe_net.row_embedding = copy.deepcopy(network.row_embedding)
    moe_net.row_project = copy.deepcopy(network.row_project)
    moe_net.icl_block = _MoEICLBlock._from_dense_icl(
        network.icl_block,
        moe_layers=normalized_moe_layers,
        num_routed_experts=num_routed_experts,
        top_k=top_k,
        routed_init_scale=routed_init_scale,
        noise_std=noise_std,
        router_init_std=router_init_std,
        generator=generator,
    )
    moe_net.train(network.training)
    moe_net._refresh_frozen_prefix()
    return moe_net


class KumoTabularMoE(KumoTabular):
    """Sparse Mixture-of-Experts variant of :class:`~sdm.models.KumoTabular`.

    Replaces selected late ``ICLBlock`` feedforward layers with
    :class:`~sdm.nn.MoEMLP` modules combining 1 always-active shared expert
    with ``top_k`` of ``num_routed_experts`` routed experts selected by an
    auxiliary-loss-free :class:`~sdm.nn.DeepSeekRouter`.

    Args:
        task: Tasks to initialize. If ``None``, initializes all supported tasks
            (or the task(s) specified by ``checkpoint`` when provided).
        size: Base Kumo Tabular model size (``"small"``, ``"medium"``, or
            ``"large"``). Defaults to ``"small"``.
        moe_layers: ``ICLBlock`` layer indices using :class:`~sdm.nn.MoEMLP`.
        num_routed_experts: Number of routed experts ``E`` per MoE layer.
        top_k: Number of active routed experts ``k`` selected per row.
        checkpoint: Optional MoE ``.pt`` checkpoint path or mapping from task
            to checkpoint path.
        pretrained: If ``True`` (and ``checkpoint is None``), initializes from
            pretrained :class:`~sdm.models.KumoTabular` weights via zero-noise
            upcycling (exact dense-equivalent predictions).
        attention_backend: Attention backend name, instance, or per-group
            mapping (``"icl"``, ``"row_embedding"``).
        device: Target device for model parameters and buffers.
    """

    def __init__(
        self,
        task: TaskLike | Iterable[TaskLike] | None = None,
        size: Literal["small", "medium", "large"] = "small",
        *,
        moe_layers: Sequence[int] = DEFAULT_MOE_LAYERS,
        num_routed_experts: int = 8,
        top_k: int = 2,
        checkpoint: Path | str | Mapping[TaskLike, Path | str] | None = None,
        pretrained: bool = False,
        attention_backend: str
        | AttentionBackend
        | Mapping[str, str | AttentionBackend] = "torch",
        device: torch.device | str | None = None,
    ) -> None:
        if checkpoint is not None and pretrained:
            raise ValueError(
                "Cannot specify both 'checkpoint' and 'pretrained=True'"
            )
        if size not in MODEL_KWARGS:
            raise ValueError(
                f"Unknown model size {size!r}; expected one of "
                f"{tuple(MODEL_KWARGS)}"
            )

        normalized_moe_layers = _normalize_moe_layers(
            moe_layers,
            MODEL_KWARGS[size]["num_icl_layers"],
        )

        if pretrained:
            self._init_from_upcycled_pretrained(
                task=task,
                size=size,
                moe_layers=normalized_moe_layers,
                num_routed_experts=num_routed_experts,
                top_k=top_k,
                routed_init_scale=0.5,
                noise_std=0.0,
                router_init_std=0.01,
                generator=None,
                attention_backend=attention_backend,
                device=device,
            )
            return

        loaded_states: dict[Task, dict[str, Tensor]] | None = None
        resolved_task = task
        if checkpoint is not None:
            resolved_task, loaded_states = self._prepare_checkpoints(
                task=task,
                checkpoint=checkpoint,
                device=device,
            )

        ICLModel.__init__(self, task=resolved_task)
        self.size = size
        self.moe_layers = normalized_moe_layers
        self.num_routed_experts = num_routed_experts
        self.top_k = top_k

        if Task.classification in self.tasks:
            self.ecoc = ECOC(max_classes=10)

        target_device = (
            torch.get_default_device()
            if checkpoint is not None and device is None
            else device
        )
        self.models: ModuleDict[TaskLike, torch.nn.Module] = ModuleDict()
        for t in self.tasks:
            network = _KumoTabularMoE(
                num_classes=10 if t == Task.classification else 0,
                num_quantiles=999 if t == Task.regression else 0,
                moe_layers=normalized_moe_layers,
                num_routed_experts=num_routed_experts,
                top_k=top_k,
                attention_backend=attention_backend,
                device=target_device,
                **MODEL_KWARGS[size],
            )
            if loaded_states is not None:
                network.load_state_dict(loaded_states[t], strict=True)
            self.models[t] = network

        self.eval()

    def _init_from_upcycled_pretrained(
        self,
        *,
        task: TaskLike | Iterable[TaskLike] | None,
        size: Literal["small", "medium", "large"],
        moe_layers: tuple[int, ...],
        num_routed_experts: int,
        top_k: int,
        routed_init_scale: float,
        noise_std: float,
        router_init_std: float,
        generator: torch.Generator | None,
        attention_backend: str
        | AttentionBackend
        | Mapping[str, str | AttentionBackend],
        device: torch.device | str | None,
    ) -> None:
        ICLModel.__init__(self, task=task)
        self.size = size
        self.moe_layers = moe_layers
        self.num_routed_experts = num_routed_experts
        self.top_k = top_k

        if Task.classification in self.tasks:
            self.ecoc = ECOC(max_classes=10)

        dense = KumoTabular(
            task=self.tasks,
            size=size,
            pretrained=True,
            attention_backend=attention_backend,
            device=device,
        )
        self.models = ModuleDict()
        for t in self.tasks:
            dense_net = cast(_KumoTabular, dense.models[t])
            self.models[t] = upcycle_kumo_network(
                dense_net,
                moe_layers=moe_layers,
                num_routed_experts=num_routed_experts,
                top_k=top_k,
                routed_init_scale=routed_init_scale,
                noise_std=noise_std,
                router_init_std=router_init_std,
                generator=generator,
            )

        self.eval()

    @staticmethod
    def _prepare_checkpoints(
        *,
        task: TaskLike | Iterable[TaskLike] | None,
        checkpoint: Path | str | Mapping[TaskLike, Path | str],
        device: torch.device | str | None,
    ) -> tuple[
        TaskLike | Iterable[TaskLike],
        dict[Task, dict[str, Tensor]],
    ]:
        if not isinstance(checkpoint, (Path, str)):
            if not checkpoint:
                raise ValueError("'checkpoint' mapping must not be empty")
            ckpt_paths: dict[Task, Path | str] = {
                Task(k): v for k, v in checkpoint.items()
            }
            if task is None:
                requested_tasks = frozenset(ckpt_paths.keys())
            elif isinstance(task, str):
                requested_tasks = frozenset({Task(task)})
            else:
                requested_tasks = frozenset(Task(t) for t in task)

            missing = requested_tasks - set(ckpt_paths.keys())
            if missing:
                names = ", ".join(sorted(str(t) for t in missing))
                raise ValueError(
                    f"Missing checkpoint path(s) for requested task(s): "
                    f"{names}"
                )

            states: dict[Task, dict[str, Tensor]] = {}
            for t in requested_tasks:
                payload = _load_checkpoint_file(ckpt_paths[t], device=device)
                state_dict = _normalize_state_dict(payload)
                if "task" in payload and Task(payload["task"]) != t:
                    raise ValueError(
                        f"Checkpoint for task {str(t)!r} declares "
                        f"mismatched task {payload['task']!r}"
                    )
                states[t] = state_dict
            return tuple(requested_tasks), states

        payload = _load_checkpoint_file(checkpoint, device=device)
        state_dict = _normalize_state_dict(payload)
        if task is None:
            inferred = _infer_task_from_checkpoint(payload, state_dict)
            return inferred, {inferred: state_dict}

        requested = (
            frozenset({Task(task)})
            if isinstance(task, str)
            else frozenset(Task(t) for t in task)
        )
        if len(requested) != 1:
            raise ValueError(
                "A single checkpoint path requires a single task; pass a "
                "task-to-path mapping when initializing multiple tasks"
            )
        (single_task,) = tuple(requested)
        if "task" in payload and Task(payload["task"]) != single_task:
            raise ValueError(
                f"Checkpoint declares task {payload['task']!r}, expected "
                f"{str(single_task)!r}"
            )
        return single_task, {single_task: state_dict}

    @classmethod
    def from_pretrained_upcycle(
        cls,
        task: TaskLike | Iterable[TaskLike] | None = None,
        size: Literal["small", "medium", "large"] = "small",
        *,
        moe_layers: Sequence[int] = DEFAULT_MOE_LAYERS,
        num_routed_experts: int = 8,
        top_k: int = 2,
        routed_init_scale: float = 0.5,
        noise_std: float = 0.01,
        router_init_std: float = 0.01,
        generator: torch.Generator | None = None,
        attention_backend: str
        | AttentionBackend
        | Mapping[str, str | AttentionBackend] = "torch",
        device: torch.device | str | None = None,
    ) -> KumoTabularMoE:
        """Create a :class:`KumoTabularMoE` upcycled from pretrained weights.

        Args:
            task: Tasks to initialize (``None`` initializes all tasks).
            size: Base Kumo Tabular model size.
            moe_layers: ``ICLBlock`` layer indices to upcycle into MoE blocks.
            num_routed_experts: Number of routed experts ``E`` per MoE layer.
            top_k: Number of active routed experts ``k`` per row.
            routed_init_scale: Fraction of ``down_proj`` allocated to routed
                experts at initialization.
            noise_std: Relative RMS Gaussian noise multiplier applied to
                routed ``w1`` and ``w2`` weights for symmetry breaking.
            router_init_std: Standard deviation for router projection init.
            generator: Optional random generator for deterministic upcycling.
            attention_backend: Attention backend name, instance, or per-group
                mapping.
            device: Target device for model parameters and buffers.

        Returns:
            Initialized :class:`KumoTabularMoE` instance in evaluation mode.
        """
        if size not in MODEL_KWARGS:
            raise ValueError(
                f"Unknown model size {size!r}; expected one of "
                f"{tuple(MODEL_KWARGS)}"
            )
        normalized_moe_layers = _normalize_moe_layers(
            moe_layers,
            MODEL_KWARGS[size]["num_icl_layers"],
        )
        instance = cls.__new__(cls)
        instance._init_from_upcycled_pretrained(
            task=task,
            size=size,
            moe_layers=normalized_moe_layers,
            num_routed_experts=num_routed_experts,
            top_k=top_k,
            routed_init_scale=routed_init_scale,
            noise_std=noise_std,
            router_init_std=router_init_std,
            generator=generator,
            attention_backend=attention_backend,
            device=device,
        )
        return instance

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: Path | str | Mapping[TaskLike, Path | str],
        *,
        attention_backend: str
        | AttentionBackend
        | Mapping[str, str | AttentionBackend] = "torch",
        device: torch.device | str | None = None,
    ) -> KumoTabularMoE:
        """Load a :class:`KumoTabularMoE` reading architecture metadata.

        Reads ``task``, ``size``, and ``moe_config`` (``moe_layers``,
        ``num_routed_experts``, ``top_k``) directly from the standalone MoE
        checkpoint dictionary (or mapping of per-task checkpoint paths).

        Args:
            checkpoint: Path to a standalone MoE ``.pt`` checkpoint, or a
                mapping from :class:`~sdm.Task` to checkpoint path.
            attention_backend: Attention backend name, instance, or per-group
                mapping.
            device: Target device for model parameters and buffers.

        Returns:
            Loaded :class:`KumoTabularMoE` instance in evaluation mode.
        """
        payloads_by_task: dict[Task, Mapping[str, Any]] = {}
        if not isinstance(checkpoint, (Path, str)):
            if not checkpoint:
                raise ValueError("'checkpoint' mapping must not be empty")
            for task_key, path in checkpoint.items():
                resolved = Task(task_key)
                payload = _load_checkpoint_file(path, device=device)
                if "task" in payload and Task(payload["task"]) != resolved:
                    raise ValueError(
                        f"Checkpoint for task {str(resolved)!r} declares "
                        f"mismatched task {payload['task']!r}"
                    )
                payloads_by_task[resolved] = payload
        else:
            payload = _load_checkpoint_file(checkpoint, device=device)
            if "task" not in payload:
                raise ValueError(
                    "Checkpoint is missing required 'task' metadata for "
                    "'from_checkpoint'"
                )
            payloads_by_task[Task(payload["task"])] = payload

        resolved_size: Literal["small", "medium", "large"] | None = None
        resolved_moe_layers: tuple[int, ...] | None = None
        resolved_num_experts: int | None = None
        resolved_top_k: int | None = None
        states_by_task: dict[Task, dict[str, Tensor]] = {}

        for t, payload in payloads_by_task.items():
            if "size" not in payload:
                raise ValueError(
                    "Checkpoint is missing required 'size' metadata for "
                    "'from_checkpoint'"
                )
            size_val = payload["size"]
            if size_val not in MODEL_KWARGS:
                raise ValueError(
                    f"Unknown checkpoint size {size_val!r}; expected one of "
                    f"{tuple(MODEL_KWARGS)}"
                )
            typed_size = cast(Literal["small", "medium", "large"], size_val)

            moe_cfg = payload.get("moe_config")
            if not isinstance(moe_cfg, Mapping):
                raise ValueError(
                    "Checkpoint is missing required 'moe_config' mapping for "
                    "'from_checkpoint'"
                )
            for key in ("moe_layers", "num_routed_experts", "top_k"):
                if key not in moe_cfg:
                    raise ValueError(
                        f"Checkpoint 'moe_config' is missing required key "
                        f"{key!r}"
                    )

            layers = _normalize_moe_layers(
                moe_cfg["moe_layers"],
                MODEL_KWARGS[typed_size]["num_icl_layers"],
            )
            num_experts = int(moe_cfg["num_routed_experts"])
            k_val = int(moe_cfg["top_k"])

            if resolved_size is None:
                resolved_size = typed_size
                resolved_moe_layers = layers
                resolved_num_experts = num_experts
                resolved_top_k = k_val
            elif (
                typed_size != resolved_size
                or layers != resolved_moe_layers
                or num_experts != resolved_num_experts
                or k_val != resolved_top_k
            ):
                raise ValueError(
                    "All per-task checkpoints passed to 'from_checkpoint' "
                    "must share the same 'size' and 'moe_config'"
                )

            states_by_task[t] = _normalize_state_dict(payload)

        assert resolved_size is not None
        assert resolved_moe_layers is not None
        assert resolved_num_experts is not None
        assert resolved_top_k is not None

        instance = cls.__new__(cls)
        ICLModel.__init__(instance, task=tuple(states_by_task.keys()))
        instance.size = resolved_size
        instance.moe_layers = resolved_moe_layers
        instance.num_routed_experts = resolved_num_experts
        instance.top_k = resolved_top_k

        if Task.classification in instance.tasks:
            instance.ecoc = ECOC(max_classes=10)

        target_device = (
            torch.get_default_device() if device is None else device
        )
        instance.models = ModuleDict()
        for t, state_dict in states_by_task.items():
            network = _KumoTabularMoE(
                num_classes=10 if t == Task.classification else 0,
                num_quantiles=999 if t == Task.regression else 0,
                moe_layers=resolved_moe_layers,
                num_routed_experts=resolved_num_experts,
                top_k=resolved_top_k,
                attention_backend=attention_backend,
                device=target_device,
                **MODEL_KWARGS[resolved_size],
            )
            network.load_state_dict(state_dict, strict=True)
            instance.models[t] = network

        instance.eval()
        return instance

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"size={self.size!r}, "
            f"moe_layers={self.moe_layers!r}, "
            f"num_routed_experts={self.num_routed_experts}, "
            f"top_k={self.top_k})"
        )
