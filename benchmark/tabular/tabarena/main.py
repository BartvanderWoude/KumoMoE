# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

r"""Run an SDM tabular model on TabArena."""

import argparse
import gc
import hashlib
import os
from pathlib import Path
from typing import Any

import torch
from tabarena.benchmark.experiment import TabArenaV0pt1ExperimentBundle
from tabarena.contexts import TabArenaContext
from tabarena.utils.config_utils import ConfigGenerator

from benchmark.tabular.model import (
    MODEL_CONFIGS,
    add_finetune_args,
    finetune_config_overrides,
)

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--model",
    choices=tuple(MODEL_CONFIGS),
    default="tabiclv2",
    help="SDM model to benchmark.",
)
parser.add_argument(
    "--dataset",
    help="Run only the selected TabArena dataset.",
)
parser.add_argument(
    "--subset",
    action="append",
    help="Filter tasks; repeat to combine filters.",
)
parser.add_argument(
    "--max_context_size",
    type=int,
    help="Subsample the context to at most this many rows.",
)
parser.add_argument(
    "--max_columns",
    type=int,
    help="Select at most this many columns per estimator.",
)
parser.add_argument(
    "--batch_size",
    type=int,
    help="Prediction batch size.",
)
parser.add_argument(
    "--attention-backend",
    choices=("torch", "fp8", "fp8_query_scale", "sage"),
    default="torch",
    help="'fp8' and 'fp8_query_scale' run FP8 attention, and 'sage' runs "
    "SageAttention2++-style INT8 attention on datasets large enough to "
    "benefit.",
)
parser.add_argument(
    "--compile",
    action="store_true",
    help="Enable torch.compile. A warm-up step compiles the graphs first.",
)
parser.add_argument(
    "--moe-cls-checkpoint",
    type=Path,
    help="MoE classification checkpoint for 'kumo-tabular-small-moe'.",
)
parser.add_argument(
    "--moe-reg-checkpoint",
    type=Path,
    help="MoE regression checkpoint for 'kumo-tabular-small-moe'.",
)
parser.add_argument(
    "--result-root",
    type=Path,
    default=(
        Path("/data/KumoMoE/evaluations/tabarena_out")
        if Path("/data/KumoMoE").is_dir()
        else Path(__file__).parent.parent / "tabarena_out"
    ),
    help="Root directory for raw TabArena predictions and artifacts.",
)
add_finetune_args(parser)
args = parser.parse_args()

os.environ["SDM_ENABLE_CATEGORY_CHECKS"] = "0"

model_config = MODEL_CONFIGS[args.model]
backend_suffix = (
    "" if args.attention_backend == "torch" else f"-{args.attention_backend}"
)
result_dir = (
    args.result_root
    / (
        model_config.name
        + backend_suffix
        + ("-compile" if args.compile else "-eager")
    )
    / "outer_model"
)


def _variant_value(key: str, value: Any) -> str:
    if key in {"moe_cls_checkpoint", "moe_reg_checkpoint"} and isinstance(
        value, str
    ):
        path = Path(value)
        digest = hashlib.sha256(
            str(path.resolve()).encode("utf-8")
        ).hexdigest()[:8]
        return f"{path.stem}-{digest}"
    return str(value)


config: dict[str, Any] = {
    "max_context_size": args.max_context_size,
    "max_columns": args.max_columns,
}
if args.batch_size is not None:
    config["ag.max_batch_size"] = args.batch_size
if (
    args.moe_cls_checkpoint is not None or args.moe_reg_checkpoint is not None
) and args.model != "kumo-tabular-small-moe":
    raise ValueError(
        "--moe-cls-checkpoint and --moe-reg-checkpoint are only supported "
        f"with --model 'kumo-tabular-small-moe' (got {args.model!r})."
    )
moe_overrides: dict[str, str] = {}
if args.moe_cls_checkpoint is not None:
    moe_overrides["moe_cls_checkpoint"] = str(args.moe_cls_checkpoint)
if args.moe_reg_checkpoint is not None:
    moe_overrides["moe_reg_checkpoint"] = str(args.moe_reg_checkpoint)
config.update(moe_overrides)

finetune_overrides = finetune_config_overrides(args)
is_finetuning = args.model.endswith("-ft")
if finetune_overrides and not is_finetuning:
    raise ValueError(
        f"--finetune_* flags were passed but --model {args.model!r} isn't "
        "a '-ft' variant, so fine-tuning is disabled and the flags would "
        "silently have no effect; pass the matching '-ft' model instead."
    )
if args.attention_backend != "torch" and is_finetuning:
    raise ValueError(
        f"--attention-backend {args.attention_backend} is only supported for "
        "inference for now; pass a model without '-ft' or drop "
        f"--attention-backend {args.attention_backend}."
    )
if args.compile and is_finetuning:
    raise ValueError("--compile is only supported for inference for now.")
config.update(finetune_overrides)

if finetune_overrides or moe_overrides:
    # tabarena's cache key is positional, not content-based; key by
    # hyperparameters so different LRs or checkpoints don't silently collide.
    variant = "_".join(
        f"{key}={_variant_value(key, value)}"
        for key, value in sorted(config.items())
    )
    result_dir = result_dir / variant
result_dir.mkdir(parents=True, exist_ok=True)
config["attention_backend"] = args.attention_backend
if args.compile:
    config["compile"] = True

generator = ConfigGenerator(
    search_space={},
    model_cls=model_config.model_cls,
    manual_configs=[config],
)
experiments = TabArenaV0pt1ExperimentBundle(
    models=[(generator, 0)],
    outer_experiments=True,
).build_experiments()
context = TabArenaContext()
jobs = context.build_jobs(
    experiments=experiments,
    subset=args.subset,
    dataset_names=[args.dataset] if args.dataset is not None else None,
)
if args.compile:
    # No timed fit or prediction may compile.
    torch.compiler.set_stance("fail_on_recompile")
for job in jobs:
    try:
        context.run_jobs(jobs=[job], expname=result_dir, register=False)
    finally:
        gc.collect()
        if torch.cuda.is_initialized():
            torch.cuda.synchronize()
            torch._C._host_emptyCache()
            torch.cuda.empty_cache()
