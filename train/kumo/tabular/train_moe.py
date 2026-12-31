# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sparse Mixture-of-Experts upcycling training loop for Kumo Tabular."""

import argparse
import json
import math
import os
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from typing import Any, Literal, cast

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.checkpoint import checkpoint as activation_checkpoint
from torch.utils.data import DataLoader
from train.kumo.tabular.loader import (
    COLUMN_BUCKETS,
    MAX_COLUMNS_LADDER,
    PriorDataset,
)
from train.kumo.tabular.optim import configure_moe_optimizers
from train.kumo.tabular.prior import make_prior

from sdm import Task
from sdm._kernels.flash_attention import load_flash_attention
from sdm.models.kumo.tabular.block import KumoTabularTransformerBlock
from sdm.models.kumo.tabular.model import (
    MODEL_KWARGS,
    KumoTabular,
    _KumoTabular,
)
from sdm.models.kumo.tabular.moe import (
    DEFAULT_MOE_LAYERS,
    _KumoTabularMoE,
    upcycle_kumo_network,
)

_DEFAULT_MOE_LAYERS_STR = ",".join(str(idx) for idx in DEFAULT_MOE_LAYERS)
DEFAULT_STORAGE_ROOT = Path("/data/KumoMoE")


def save_checkpoint(path: Path, state: dict[str, Any]) -> None:
    """Atomically replace a checkpoint after writing it in full."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def parse_moe_layers(raw: str) -> tuple[int, ...]:
    """Parse a comma-separated list of ICLBlock layer indices."""
    parts = [part.strip() for part in raw.split(",") if part.strip()]
    if not parts:
        raise ValueError("--moe-layers must specify at least one layer index")
    return tuple(sorted({int(part) for part in parts}))


def resolve_precision(
    precision: str,
    device: torch.device,
) -> Literal["fp32", "fp16", "bf16"]:
    """Resolve training precision from CLI selection and device capability."""
    if precision == "auto":
        if device.type == "cuda":
            major, _ = torch.cuda.get_device_capability(device)
            return "bf16" if major >= 8 else "fp16"
        return "fp32"
    if precision == "fp32":
        return "fp32"
    if precision == "fp16":
        return "fp16"
    if precision == "bf16":
        return "bf16"
    raise ValueError(
        f"Unsupported precision {precision!r}; expected 'auto', 'fp32', "
        "'fp16', or 'bf16'"
    )


def bias_rate_at_step(
    step: int,
    *,
    max_steps: int,
    base_rate: float,
    freeze_proportion: float,
) -> float:
    """Return DeepSeek router nudging-bias update rate at 0-indexed step."""
    freeze_step = math.floor(freeze_proportion * max_steps)
    if 0 <= step < freeze_step:
        return base_rate
    return 0.0


@torch.no_grad()
def step_router_biases(
    model: _KumoTabularMoE,
    *,
    rate: float,
    world_size: int = 1,
) -> Tensor:
    """Reduce per-layer router loads across DDP ranks and update biases."""
    moe_modules = [moe for _, moe in model.iter_moe_modules()]
    loads = torch.stack(
        [moe.router._step_load for moe in moe_modules],
        dim=0,
    )  # [L_moe, E]
    if world_size > 1 and dist.is_initialized():
        dist.all_reduce(loads, op=dist.ReduceOp.SUM)
    for idx, moe in enumerate(moe_modules):
        moe.router.update_bias(rate, counts=loads[idx])
    return loads


def format_router_diagnostics(
    model: _KumoTabularMoE,
    *,
    global_loads: Tensor | None = None,
) -> str:
    """Format per-layer router load-balance and RMS telemetry lines."""
    moe_items = list(model.iter_moe_modules())
    if global_loads is not None:
        expected = (len(moe_items), model.num_routed_experts)
        if global_loads.shape != expected:
            raise ValueError(
                f"'global_loads' must have shape {expected} "
                f"(got {tuple(global_loads.shape)})"
            )

    lines: list[str] = []
    for idx, (layer_idx, moe) in enumerate(moe_items):
        counts = None if global_loads is None else global_loads[idx]
        metrics = moe.last_metrics(counts=counts)
        lines.append(
            f"  L{layer_idx:02d}: "
            f"entropy={metrics.normalized_entropy:.3f} "
            f"max/mean={metrics.max_over_mean_load:.2f} "
            f"active={metrics.active_experts}/{moe.num_routed_experts} "
            f"bias=[{metrics.bias_min:+.4f},{metrics.bias_max:+.4f}] "
            f"routed/shared_rms={metrics.routed_to_shared_rms:.3f}"
        )
    return "\n".join(lines)


def _normalize_checkpoint_state_dict(
    payload: Mapping[str, Any],
) -> dict[str, Tensor]:
    """Extract and normalize a dense or MoE Kumo Tabular state dict."""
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


def _validate_checkpoint_metadata(
    payload: Mapping[str, Any],
    *,
    task: Task,
    size: str,
) -> None:
    """Validate optional task and size metadata against CLI arguments."""
    if "task" in payload and Task(payload["task"]) != task:
        raise ValueError(
            f"Checkpoint task {payload['task']!r} does not match "
            f"--task {task.value!r}"
        )
    if "size" in payload and payload["size"] != size:
        raise ValueError(
            f"Checkpoint size {payload['size']!r} does not match "
            f"--size {size!r}"
        )


def _init_moe_model(
    *,
    task: Task,
    size: Literal["small", "medium", "large"],
    moe_layers: Sequence[int],
    num_routed_experts: int,
    top_k: int,
    routed_init_scale: float,
    noise_std: float,
    seed: int,
    attention_backend: str,
    device: torch.device,
    init_checkpoint: Path | None = None,
    rank: int = 0,
    world_size: int = 1,
) -> _KumoTabularMoE:
    """Initialize an upcycled or checkpoint-loaded ``_KumoTabularMoE``."""
    num_classes = 10 if task == Task.classification else 0
    num_quantiles = 999 if task == Task.regression else 0
    upcycle_generator = torch.Generator(device="cpu").manual_seed(seed)

    if init_checkpoint is not None:
        loaded = torch.load(
            init_checkpoint,
            map_location="cpu",
            weights_only=True,
        )
        if not isinstance(loaded, Mapping):
            raise TypeError(
                f"Expected checkpoint at {str(init_checkpoint)!r} to be a "
                f"mapping, got {type(loaded).__name__}"
            )
        _validate_checkpoint_metadata(loaded, task=task, size=size)
        state_dict = _normalize_checkpoint_state_dict(loaded)
        is_moe = isinstance(loaded.get("moe_config"), Mapping) or any(
            ".mlp.router." in key for key in state_dict
        )
        if is_moe:
            model = _KumoTabularMoE(
                num_classes=num_classes,
                num_quantiles=num_quantiles,
                moe_layers=moe_layers,
                num_routed_experts=num_routed_experts,
                top_k=top_k,
                attention_backend=attention_backend,
                device=device,
                **MODEL_KWARGS[size],
            )
            model.load_state_dict(state_dict, strict=True)
            return model.train()

        dense_net = _KumoTabular(
            num_classes=num_classes,
            num_quantiles=num_quantiles,
            attention_backend=attention_backend,
            device="cpu",
            **MODEL_KWARGS[size],
        )
        dense_net.load_state_dict(state_dict, strict=True)
        model = upcycle_kumo_network(
            dense_net,
            moe_layers=moe_layers,
            num_routed_experts=num_routed_experts,
            top_k=top_k,
            routed_init_scale=routed_init_scale,
            noise_std=noise_std,
            generator=upcycle_generator,
        ).to(device)
        del dense_net
        return model.train()

    if world_size > 1 and dist.is_initialized() and rank != 0:
        dist.barrier()
    dense = KumoTabular(
        task=task,
        size=size,
        pretrained=True,
        attention_backend=attention_backend,
        device="cpu",
    )
    if world_size > 1 and dist.is_initialized() and rank == 0:
        dist.barrier()

    dense_net = cast(_KumoTabular, dense.models[task])
    model = upcycle_kumo_network(
        dense_net,
        moe_layers=moe_layers,
        num_routed_experts=num_routed_experts,
        top_k=top_k,
        routed_init_scale=routed_init_scale,
        noise_std=noise_std,
        generator=upcycle_generator,
    ).to(device)
    del dense, dense_net
    return model.train()


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for sparse MoE upcycling training."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--task",
        type=Task,
        choices=(Task.classification, Task.regression),
        default=Task.classification,
    )
    parser.add_argument(
        "--size",
        choices=("small", "medium", "large"),
        default="small",
    )
    initialization = parser.add_mutually_exclusive_group()
    initialization.add_argument(
        "--init-checkpoint",
        type=Path,
        default=None,
        help="Optional local dense or MoE checkpoint; defaults to HF download",
    )
    initialization.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Resume model and training state from a recovery checkpoint",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=DEFAULT_STORAGE_ROOT / "checkpoints" / "moe",
        help="Directory for periodic recovery checkpoints (retains 5 newest)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_STORAGE_ROOT / "models" / "ckpt-kumo-small-moe.pt",
        help="Final standalone MoE checkpoint output path",
    )
    parser.add_argument(
        "--moe-layers",
        type=str,
        default=_DEFAULT_MOE_LAYERS_STR,
        help="Comma-separated ICLBlock layer indices to upcycle",
    )
    parser.add_argument("--num-routed-experts", type=int, default=8)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--routed-init-scale", type=float, default=0.5)
    parser.add_argument("--noise-std", type=float, default=0.01)
    parser.add_argument(
        "--train-scope",
        choices=("moe_only", "moe_and_upper", "full"),
        default="moe_only",
    )
    parser.add_argument("--lr", type=float, default=4e-5)
    parser.add_argument("--router-lr-mult", type=float, default=5.0)
    parser.add_argument("--bias-update-rate", type=float, default=1e-3)
    parser.add_argument("--bias-freeze-proportion", type=float, default=0.8)
    parser.add_argument("--max-steps", type=int, default=20_000)
    parser.add_argument("--min-rows", type=int, default=400)
    parser.add_argument("--max-rows", type=int, default=10_240)
    parser.add_argument(
        "--max-columns-ladder",
        type=json.loads,
        default=MAX_COLUMNS_LADDER,
        help="JSON [row upper bound, column cap] pairs; null means unbounded",
    )
    parser.add_argument("--min-train-size", type=float, default=0.3)
    parser.add_argument("--max-train-size", type=float, default=0.9)
    parser.add_argument(
        "--replay-small",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Mix shorter tables into variable-length training",
    )
    parser.add_argument("--global-batch-size", type=int, default=64)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument(
        "--mem-preserve-threshold",
        type=int,
        default=2048,
        help="Row threshold for activation checkpointing and smaller "
        "microbatches; 0 disables both",
    )
    parser.add_argument("--warmup-proportion", type=float, default=0.05)
    parser.add_argument("--lr-end-factor", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument(
        "--precision",
        choices=("auto", "fp32", "fp16", "bf16"),
        default="auto",
    )
    parser.add_argument("--log-interval", type=int, default=50)
    parser.add_argument("--save-interval", type=int, default=1000)
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Compile the training forward and backward",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--attention-backend",
        choices=("torch", "fa3"),
        default="torch",
        help="Use FlashAttention-3 with FP16/BF16 on Hopper GPUs",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="Sampling workers per rank; 0 inline, -1 uses allocated CPUs",
    )
    parser.add_argument("--prefetch", type=int, default=2)
    parser.add_argument(
        "--keep-trivial-prob",
        type=float,
        default=0.5,
        help="Probability of allowing trivial datasets through quality checks",
    )
    parser.add_argument("--correlated-block-prob", type=float, default=0.3)
    parser.add_argument("--relabel-prob", type=float, default=0.1)
    parser.add_argument("--coarsen-prob", type=float, default=0.1)
    parser.add_argument("--high-cardinality-prob", type=float, default=0.05)
    parser.add_argument("--y-heavy-tail-prob", type=float, default=0.2)
    parser.add_argument(
        "--structured-missingness-prob",
        type=float,
        default=0.2,
    )
    parser.add_argument("--mcar-missingness-prob", type=float, default=0.01)
    parser.add_argument(
        "--near-empty-missingness-prob",
        type=float,
        default=0.05,
    )
    parser.add_argument(
        "--latent-driver-missingness-prob",
        type=float,
        default=0.03,
    )
    parser.add_argument("--softmax-argmax-prob", type=float, default=0.15)
    parser.add_argument("--min-regression-train-std", type=float, default=0.1)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Run sparse Mixture-of-Experts upcycling training."""
    args = build_parser().parse_args(argv)
    if args.min_rows == args.max_rows:
        args.replay_small = False

    world_size = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    workers = args.workers
    if workers < 0:
        cpus = (
            len(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else (os.cpu_count() or 1)
        )
        workers = max(1, cpus // int(os.environ.get("LOCAL_WORLD_SIZE", 1)))
    if torch.cuda.is_available():
        device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")

    initialized_dist = False
    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
        initialized_dist = True

    batches: Iterator[Any] | None = None
    stop_event: Any = None
    try:
        if args.min_rows > args.max_rows:
            raise ValueError("--min-rows must not exceed --max-rows")
        if args.log_interval <= 0:
            raise ValueError("--log-interval must be positive")
        if args.save_interval <= 0:
            raise ValueError("--save-interval must be positive")
        if args.global_batch_size % (world_size * args.group_size):
            raise ValueError(
                "global_batch_size must be divisible by "
                "world_size * group_size"
            )
        if args.compile and (
            args.min_rows != args.max_rows or args.replay_small
        ):
            raise ValueError("--compile requires a fixed sequence length")

        batch_size = args.global_batch_size // world_size
        group_size = args.group_size
        if world_size > 1:
            counts = [None] * world_size
            dist.all_gather_object(counts, workers)
            if len(set(counts)) != 1:
                raise ValueError("Use equal worker counts on all ranks")

        if args.resume is None and any(args.checkpoint_dir.glob("step-*.pt")):
            raise FileExistsError(
                f"{args.checkpoint_dir} already contains recovery "
                "checkpoints; pass --resume or choose another --checkpoint-dir"
            )

        resolved_precision = resolve_precision(args.precision, device)
        if args.attention_backend == "fa3":
            if (
                device.type != "cuda"
                or torch.cuda.get_device_capability(device)[0] != 9
                or resolved_precision == "fp32"
            ):
                raise ValueError(
                    "--attention-backend fa3 requires Hopper FP16/BF16"
                )
            load_flash_attention()

        moe_layers = parse_moe_layers(args.moe_layers)
        num_routed_experts = args.num_routed_experts
        top_k = args.top_k

        checkpoint: Mapping[str, Any] = {}
        step = skipped = 0
        torch.manual_seed(args.seed + rank)

        if args.resume is not None:
            loaded_resume = torch.load(
                args.resume,
                map_location="cpu",
                weights_only=True,
            )
            if not isinstance(loaded_resume, Mapping):
                raise TypeError(
                    f"Expected recovery checkpoint at {str(args.resume)!r} "
                    f"to be a mapping, got {type(loaded_resume).__name__}"
                )
            checkpoint = loaded_resume
            step = int(checkpoint["step"])
            skipped = int(checkpoint["skipped_steps"])
            resume_cfg = checkpoint.get("moe_config")
            if isinstance(resume_cfg, Mapping):
                moe_layers = tuple(
                    sorted({int(idx) for idx in resume_cfg["moe_layers"]})
                )
                num_routed_experts = int(resume_cfg["num_routed_experts"])
                top_k = int(resume_cfg["top_k"])
            if rank == 0:
                print(  # noqa: T201
                    f"Resuming {args.resume} at step {step}",
                    flush=True,
                )
            model = _KumoTabularMoE(
                num_classes=10 if args.task == Task.classification else 0,
                num_quantiles=999 if args.task == Task.regression else 0,
                moe_layers=moe_layers,
                num_routed_experts=num_routed_experts,
                top_k=top_k,
                attention_backend=args.attention_backend,
                device=device,
                **MODEL_KWARGS[args.size],
            ).train()
            model.load_state_dict(
                _normalize_checkpoint_state_dict(checkpoint),
                strict=True,
            )
        else:
            model = _init_moe_model(
                task=args.task,
                size=args.size,
                moe_layers=moe_layers,
                num_routed_experts=num_routed_experts,
                top_k=top_k,
                routed_init_scale=args.routed_init_scale,
                noise_std=args.noise_std,
                seed=args.seed,
                attention_backend=args.attention_backend,
                device=device,
                init_checkpoint=args.init_checkpoint,
                rank=rank,
                world_size=world_size,
            )

        model.set_train_scope(args.train_scope)
        optimizers, schedulers = configure_moe_optimizers(
            model=model,
            lr=args.lr,
            router_lr_mult=args.router_lr_mult,
            warmup_proportion=args.warmup_proportion,
            max_steps=args.max_steps,
            lr_end_factor=args.lr_end_factor,
        )
        if args.resume is not None:
            for optimizer, state in zip(
                optimizers,
                checkpoint["optimizers"],
                strict=True,
            ):
                optimizer.load_state_dict(state)
            for scheduler, state in zip(
                schedulers,
                checkpoint["schedulers"],
                strict=True,
            ):
                scheduler.load_state_dict(state)

        checkpoint_activations = False

        def checkpoint_block(
            function: Callable[..., Any],
            *block_args: Any,
            **block_kwargs: Any,
        ) -> Any:
            if checkpoint_activations and torch.is_grad_enabled():
                return activation_checkpoint(
                    function,
                    *block_args,
                    use_reentrant=False,
                    **block_kwargs,
                )
            return function(*block_args, **block_kwargs)

        if args.mem_preserve_threshold > 0:
            for block in model.modules():
                if isinstance(block, KumoTabularTransformerBlock) and any(
                    param.requires_grad for param in block.parameters()
                ):
                    block.forward = partial(
                        checkpoint_block,
                        block.forward,
                    )

        model.forward = model.forward_train  # ty: ignore[invalid-assignment]
        max_context_length = 0
        if args.compile:
            max_context_length = min(
                max(int(args.max_rows * args.max_train_size), 1),
                args.max_rows - 1,
            )
            torch._dynamo.config.cache_size_limit = max(
                torch._dynamo.config.cache_size_limit,
                len(COLUMN_BUCKETS),
            )
            model.compile(fullgraph=True, dynamic=False)

        train_model: torch.nn.Module = (
            DDP(
                model,
                device_ids=[local_rank] if device.type == "cuda" else None,
            )
            if world_size > 1
            else model
        )

        prior = make_prior(
            args.task,
            correlated_block_prob=args.correlated_block_prob,
            relabel_prob=args.relabel_prob,
            coarsen_prob=args.coarsen_prob,
            high_cardinality_prob=args.high_cardinality_prob,
            y_heavy_tail_prob=args.y_heavy_tail_prob,
            structured_missingness_prob=args.structured_missingness_prob,
            mcar_missingness_prob=args.mcar_missingness_prob,
            near_empty_missingness_prob=args.near_empty_missingness_prob,
            latent_driver_missingness_prob=args.latent_driver_missingness_prob,
            softmax_argmax_prob=args.softmax_argmax_prob,
        )
        max_columns_ladder = tuple(
            (limit, cap) for limit, cap in args.max_columns_ladder
        )
        mp_ctx = (
            torch.multiprocessing.get_context("spawn") if workers else None
        )
        stop_event = mp_ctx.Event() if mp_ctx is not None else None
        batches = iter(
            DataLoader(
                PriorDataset(
                    prior=prior,
                    batch_size=batch_size,
                    group_size=group_size,
                    min_rows=args.min_rows,
                    max_rows=args.max_rows,
                    min_train_size=args.min_train_size,
                    max_train_size=args.max_train_size,
                    replay_small=args.replay_small,
                    seed=args.seed + step * world_size,
                    rank=rank,
                    world_size=world_size,
                    keep_trivial_prob=args.keep_trivial_prob,
                    min_regression_train_std=args.min_regression_train_std,
                    robust_regression_probe=args.y_heavy_tail_prob > 0,
                    max_columns_ladder=max_columns_ladder,
                    stop_event=stop_event,
                ),
                batch_size=None,
                num_workers=workers,
                prefetch_factor=args.prefetch if workers else None,
                pin_memory=bool(workers and device.type == "cuda"),
                multiprocessing_context=mp_ctx,
            )
        )

        dtype = {
            "fp32": torch.float32,
            "fp16": torch.float16,
            "bf16": torch.bfloat16,
        }[resolved_precision]
        scaler = torch.amp.GradScaler(
            device.type,
            enabled=resolved_precision == "fp16",
        )
        if args.resume is not None and checkpoint.get("scaler"):
            scaler.load_state_dict(checkpoint["scaler"])
        del checkpoint

        moe_config: dict[str, Any] = {
            "moe_layers": tuple(int(idx) for idx in model.moe_layers),
            "num_routed_experts": int(model.num_routed_experts),
            "top_k": int(model.top_k),
        }
        quantile_levels = (
            torch.linspace(0.001, 0.999, 999, device=device)
            if args.task == Task.regression
            else None
        )

        consecutive_skips = 0
        while step < args.max_steps:
            groups = next(batches)
            num_rows = groups[0].x.size(1)
            checkpoint_activations = (
                args.mem_preserve_threshold > 0
                and num_rows > args.mem_preserve_threshold
            )

            microbatch_size = group_size
            if (
                args.mem_preserve_threshold > 0
                and num_rows >= 2 * args.mem_preserve_threshold
            ):
                microbatch_size = max(
                    1,
                    group_size * args.mem_preserve_threshold // num_rows,
                )
                while group_size % microbatch_size:
                    microbatch_size -= 1

            for optimizer in optimizers:
                optimizer.zero_grad(set_to_none=True)
            for _, moe in model.iter_moe_modules():
                moe.router.reset_step_load()

            loss_sum = torch.zeros((), device=device)
            processed = 0
            for group in groups:
                train_size = group.train_size
                for start in range(0, group_size, microbatch_size):
                    batch = slice(start, start + microbatch_size)
                    x = group.x[batch].to(device, non_blocking=True)
                    y = group.y[batch].to(device, non_blocking=True)
                    y_context, y_query = y[:, :train_size], y[:, train_size:]
                    categorical_mask = group.categorical_mask[batch].to(
                        device,
                        non_blocking=True,
                    )
                    padding = group.max_column_width - x.size(-1)
                    if args.compile and padding:
                        x = F.pad(x, (0, padding))
                        categorical_mask = F.pad(
                            categorical_mask,
                            (0, padding),
                        )
                    y_input = y_context
                    context_lengths = None
                    if args.compile:
                        y_input = F.pad(
                            y_context,
                            (0, max_context_length - train_size),
                        )
                        context_lengths = torch.full(
                            (x.size(0),),
                            train_size,
                            dtype=torch.int32,
                            device=device,
                        )
                    processed += x.size(0)
                    sync = (
                        train_model.no_sync()
                        if isinstance(train_model, DDP)
                        and processed < batch_size
                        else nullcontext()
                    )
                    with sync:
                        with torch.autocast(
                            device_type=device.type,
                            dtype=dtype,
                            enabled=resolved_precision != "fp32",
                        ):
                            out = train_model(
                                x=x,
                                y=y_input,
                                categorical_mask=categorical_mask,
                                train_size=context_lengths,
                                num_columns=group.num_columns[batch].to(
                                    device,
                                    non_blocking=True,
                                ),
                            )
                        if args.compile:
                            out = out[:, train_size:]
                        out = out.float()
                        if args.task == Task.classification:
                            present = F.one_hot(
                                y_context,
                                num_classes=out.size(-1),
                            ).any(dim=-2)
                            out = out.masked_fill(
                                ~present.unsqueeze(-2),
                                torch.finfo(out.dtype).min,
                            )
                            loss = F.cross_entropy(
                                out.flatten(0, -2),
                                y_query.flatten(),
                            )
                        else:
                            assert quantile_levels is not None
                            diff = y_query.unsqueeze(-1) - out
                            loss = torch.maximum(
                                quantile_levels * diff,
                                (quantile_levels - 1) * diff,
                            ).mean()
                        weight = x.size(0) / batch_size
                        scaler.scale(loss * weight).backward()
                    loss_sum += loss.detach() * weight

            for optimizer in optimizers:
                scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=args.grad_clip,
            )
            if not norm.isfinite():
                scaler.update()
                skipped += 1
                consecutive_skips += 1
                if consecutive_skips >= 100:
                    raise FloatingPointError(
                        "100 consecutive nonfinite updates"
                    )
                continue

            for optimizer in optimizers:
                scaler.step(optimizer)
            scaler.update()

            bias_rate = bias_rate_at_step(
                step,
                max_steps=args.max_steps,
                base_rate=args.bias_update_rate,
                freeze_proportion=args.bias_freeze_proportion,
            )
            global_loads = step_router_biases(
                model,
                rate=bias_rate,
                world_size=world_size,
            )

            for scheduler in schedulers:
                scheduler.step()

            step += 1
            consecutive_skips = 0

            should_log = (
                step == 1
                or step % args.log_interval == 0
                or step == args.max_steps
            )
            if should_log:
                loss_mean = loss_sum.clone()
                if world_size > 1 and dist.is_initialized():
                    dist.all_reduce(loss_mean, op=dist.ReduceOp.SUM)
                    loss_mean /= world_size
                if rank == 0:
                    current_lr = (
                        schedulers[0].get_last_lr()[0]
                        if schedulers
                        else args.lr
                    )
                    diagnostics = format_router_diagnostics(
                        model,
                        global_loads=global_loads,
                    )
                    print(  # noqa: T201
                        f"step={step}/{args.max_steps} "
                        f"loss={float(loss_mean):.6f} "
                        f"grad_norm={float(norm):.4f} "
                        f"lr={current_lr:.3e} "
                        f"bias_rate={bias_rate:.1e} "
                        f"skipped={skipped}\n"
                        f"{diagnostics}",
                        flush=True,
                    )

            if step % args.save_interval == 0 or step == args.max_steps:
                if rank == 0:
                    save_checkpoint(
                        path=args.checkpoint_dir / f"step-{step:012d}.pt",
                        state={
                            "model": model.state_dict(),
                            "optimizers": [
                                opt.state_dict() for opt in optimizers
                            ],
                            "schedulers": [
                                sch.state_dict() for sch in schedulers
                            ],
                            "scaler": scaler.state_dict(),
                            "step": int(step),
                            "skipped_steps": int(skipped),
                            "moe_config": moe_config,
                        },
                    )
                    for old_path in sorted(
                        args.checkpoint_dir.glob("step-*.pt")
                    )[:-5]:
                        old_path.unlink()
                if world_size > 1 and dist.is_initialized():
                    dist.barrier()

        if stop_event is not None:
            stop_event.set()
            for _ in batches:
                pass
        batches = None

        if rank == 0:
            save_checkpoint(
                path=args.output,
                state={
                    "model": model.state_dict(),
                    "task": args.task.value,
                    "size": args.size,
                    "precision": resolved_precision,
                    "moe_config": moe_config,
                },
            )
        if world_size > 1 and dist.is_initialized():
            dist.barrier()
    finally:
        if stop_event is not None:
            stop_event.set()
        if batches is not None:
            shutdown = getattr(batches, "_shutdown_workers", None)
            if callable(shutdown):
                shutdown()
            batches = None
        if initialized_dist and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
