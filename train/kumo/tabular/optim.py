# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math
from collections import defaultdict
from collections.abc import Callable, Iterable
from typing import Any, Literal, overload

import torch
from torch import Tensor

from sdm.models.kumo.tabular.model import _KumoTabular
from sdm.nn import DeepSeekRouter, LogScale, MoEMLP

if not hasattr(torch.optim, "Muon"):
    raise RuntimeError("BatchedMuon requires PyTorch >= 2.9.")


class BatchedMuon(torch.optim.Muon):
    """Muon optimizer that batches updates for equal-shaped 2D/3D tensors."""

    def __init__(
        self,
        params: Iterable[Tensor] | Iterable[dict[str, Any]],
        lr: float = 1e-3,
        weight_decay: float = 0.1,
        adjust_lr_fn: Literal["original", "match_rms_adamw"] | None = None,
        *,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_coefficients: tuple[float, float, float] = (
            3.4445,
            -4.7750,
            2.0315,
        ),
        eps: float = 1e-7,
        ns_steps: int = 5,
    ) -> None:
        if not lr >= 0.0:
            raise ValueError(f"Learning rate should be >= 0 but is: {lr}")
        if not momentum >= 0.0:
            raise ValueError(f"momentum should be >= 0 but is: {momentum}")
        if not weight_decay >= 0.0:
            raise ValueError(
                f"weight decay should be >= 0 but is: {weight_decay}"
            )

        defaults: dict[str, Any] = {
            "lr": lr,
            "weight_decay": weight_decay,
            "momentum": momentum,
            "nesterov": nesterov,
            "ns_coefficients": ns_coefficients,
            "eps": eps,
            "ns_steps": ns_steps,
            "adjust_lr_fn": adjust_lr_fn,
        }
        torch.optim.Optimizer.__init__(self, params, defaults)

        for group in self.param_groups:
            for p in group["params"]:
                if p.ndim not in (2, 3):
                    raise ValueError(
                        "BatchedMuon only supports 2D and 3D parameters "
                        f"whereas we found a parameter with size: {p.size()}"
                    )

    @overload
    def step(self, closure: None = None) -> None: ...

    @overload
    def step(self, closure: Callable[[], float]) -> float: ...

    @torch.no_grad()
    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        """Perform one optimizer step."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            batches: dict[
                tuple[torch.Size, torch.device, torch.dtype],
                list[tuple[Tensor, Tensor, Tensor]],
            ] = defaultdict(list)
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                state = self.state[parameter]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(parameter.grad)
                key = (parameter.shape, parameter.device, parameter.dtype)
                batches[key].append(
                    (parameter, parameter.grad, state["momentum_buffer"])
                )

            for entries in batches.values():
                parameters, gradients, buffers = map(list, zip(*entries))
                torch._foreach_lerp_(buffers, gradients, 1 - group["momentum"])
                updates = (
                    torch._foreach_lerp(gradients, buffers, group["momentum"])
                    if group["nesterov"]
                    else buffers
                )
                stacked = torch.stack(updates)
                update_shape = stacked.shape
                if stacked.ndim == 4:
                    stacked = stacked.flatten(0, 1)  # [B * E, rows, columns]
                x = stacked.bfloat16()  # [N, rows, columns]
                transpose = x.size(-2) > x.size(-1)
                if transpose:
                    x = x.transpose(-2, -1)
                x.div_(
                    x.norm(dim=(-2, -1), keepdim=True).clamp(min=group["eps"])
                )
                a, b, c = group["ns_coefficients"]
                for _ in range(group["ns_steps"]):
                    gram = x @ x.transpose(-2, -1)
                    polynomial = torch.baddbmm(
                        gram, gram, gram, beta=b, alpha=c
                    )
                    x = torch.baddbmm(x, polynomial, x, beta=a)
                if transpose:
                    x = x.transpose(-2, -1)
                if len(update_shape) == 4:
                    x = x.reshape(update_shape)  # [B, E, rows, columns]

                rows, columns = parameters[0].shape[-2:]
                if group["adjust_lr_fn"] in (None, "original"):
                    scale = math.sqrt(max(1, rows / columns))
                elif group["adjust_lr_fn"] == "match_rms_adamw":
                    scale = 0.2 * math.sqrt(max(rows, columns))
                else:
                    raise AssertionError(group["adjust_lr_fn"])
                lr = group["lr"]
                torch._foreach_mul_(parameters, 1 - lr * group["weight_decay"])
                torch._foreach_add_(
                    parameters, list(x.unbind()), alpha=-lr * scale
                )
        return loss


def _build_schedulers(
    optimizers: list[torch.optim.Optimizer],
    *,
    warmup_proportion: float,
    max_steps: int,
    lr_end_factor: float,
) -> list[torch.optim.lr_scheduler.LambdaLR]:
    """Attach linear-warmup plus cosine-decay LambdaLR schedulers."""
    warmup_steps = round(warmup_proportion * max_steps)

    def lr_factor(step: int) -> float:
        """Return the warmup and cosine learning-rate multiplier."""
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = min(
            1.0,
            (step - warmup_steps) / max(1, max_steps - warmup_steps),
        )
        return lr_end_factor + (1 - lr_end_factor) * 0.5 * (
            1 + math.cos(math.pi * progress)
        )

    return [
        torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_factor)
        for optimizer in optimizers
    ]


def configure_optimizers(
    model: _KumoTabular,
    *,
    lr: float,
    warmup_proportion: float,
    max_steps: int,
    lr_end_factor: float,
) -> tuple[
    list[torch.optim.Optimizer], list[torch.optim.lr_scheduler.LambdaLR]
]:
    """Configure the optimizers and learning-rate schedulers."""
    # Label projections and output heads use AdamW.
    adamw = {
        id(parameter)
        for name, module in model.named_modules()
        if name.endswith((".y_emb", ".y_lin", ".head"))
        for parameter in module.parameters()
    }
    # Log-scale modules use AdamW.
    scales = {
        id(parameter)
        for module in model.modules()
        if isinstance(module, LogScale)
        for parameter in module.parameters()
    }
    # All other Linear weights go to Muon.
    muon_ids = (
        {
            id(module.weight)
            for module in model.modules()
            if isinstance(module, torch.nn.Linear)
        }
        - adamw
        - scales
    )
    muon, decay, no_decay = [], [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if id(parameter) in muon_ids:
            muon.append(parameter)
        elif id(parameter) in scales or (
            parameter.ndim >= 2
            and not name.endswith((".num_freq", ".cat_freq"))
        ):
            decay.append(parameter)
        else:
            no_decay.append(parameter)
    optimizers: list[torch.optim.Optimizer] = [
        BatchedMuon(
            muon,
            lr=lr,
            weight_decay=0.01,
            adjust_lr_fn="match_rms_adamw",
        ),
        torch.optim.AdamW(
            [{"params": decay}, {"params": no_decay, "weight_decay": 0.0}],
            lr=lr,
            fused=next(model.parameters()).is_cuda,
        ),
    ]
    schedulers = _build_schedulers(
        optimizers,
        warmup_proportion=warmup_proportion,
        max_steps=max_steps,
        lr_end_factor=lr_end_factor,
    )
    return optimizers, schedulers


def configure_moe_optimizers(
    model: torch.nn.Module,
    *,
    lr: float,
    router_lr_mult: float = 5.0,
    warmup_proportion: float,
    max_steps: int,
    lr_end_factor: float,
) -> tuple[
    list[torch.optim.Optimizer], list[torch.optim.lr_scheduler.LambdaLR]
]:
    """Configure MoE optimizers (2D/3D BatchedMuon + differential-LR AdamW)."""
    adamw = {
        id(parameter)
        for name, module in model.named_modules()
        if name.rpartition(".")[2] in {"y_emb", "y_lin", "head"}
        for parameter in module.parameters()
    }
    scales = {
        id(parameter)
        for module in model.modules()
        if isinstance(module, LogScale)
        for parameter in module.parameters()
    }
    router_params = {
        id(parameter)
        for module in model.modules()
        if isinstance(module, DeepSeekRouter)
        for parameter in module.parameters()
    }
    router_weights = {
        id(module.proj.weight)
        for module in model.modules()
        if isinstance(module, DeepSeekRouter)
    }
    moe_weights = {
        id(parameter)
        for module in model.modules()
        if isinstance(module, MoEMLP)
        for parameter in (
            module.w1,
            module.w2,
            *(
                sub.weight
                for sub in module.shared_expert.modules()
                if isinstance(sub, torch.nn.Linear)
            ),
        )
    }
    moe_biases = {
        id(parameter)
        for module in model.modules()
        if isinstance(module, MoEMLP)
        for parameter in (module.b1, module.b2)
        if parameter is not None
    }
    linear_weights = (
        {
            id(module.weight)
            for module in model.modules()
            if isinstance(module, torch.nn.Linear) and module.weight.ndim == 2
        }
        - adamw
        - scales
        - router_params
    )
    muon_ids = moe_weights | linear_weights

    muon: list[Tensor] = []
    router: list[Tensor] = []
    decay: list[Tensor] = []
    no_decay: list[Tensor] = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        param_id = id(parameter)
        param_name = name.rpartition(".")[2]
        if param_id in muon_ids:
            muon.append(parameter)
        elif param_id in router_weights:
            router.append(parameter)
        elif param_id not in moe_biases and (
            param_id in scales
            or (
                parameter.ndim >= 2
                and param_name not in {"num_freq", "cat_freq"}
            )
        ):
            decay.append(parameter)
        else:
            no_decay.append(parameter)

    optimizers: list[torch.optim.Optimizer] = []
    if muon:
        optimizers.append(
            BatchedMuon(
                muon,
                lr=lr,
                weight_decay=0.01,
                adjust_lr_fn="match_rms_adamw",
            )
        )

    adamw_groups: list[dict[str, Any]] = []
    if router:
        adamw_groups.append(
            {
                "params": router,
                "lr": lr * router_lr_mult,
                "weight_decay": 0.0,
            }
        )
    if decay:
        adamw_groups.append(
            {
                "params": decay,
                "lr": lr,
                "weight_decay": 0.01,
            }
        )
    if no_decay:
        adamw_groups.append(
            {
                "params": no_decay,
                "lr": lr,
                "weight_decay": 0.0,
            }
        )
    if adamw_groups:
        fused = any(
            parameter.is_cuda
            for parameter in model.parameters()
            if parameter.requires_grad
        )
        optimizers.append(
            torch.optim.AdamW(
                adamw_groups,
                lr=lr,
                weight_decay=0.01,
                fused=fused,
            )
        )

    schedulers = _build_schedulers(
        optimizers,
        warmup_proportion=warmup_proportion,
        max_steps=max_steps,
        lr_end_factor=lr_end_factor,
    )
    return optimizers, schedulers
