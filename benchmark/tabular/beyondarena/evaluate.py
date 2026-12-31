# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

r"""Evaluate SDM tabular model results on BeyondArena."""

import argparse
from pathlib import Path

from tabarena.contexts import BeyondArenaContext
from tabarena.end_to_end import EndToEnd
from tabarena.models import MethodMetadata

from benchmark.tabular.model import MODEL_CONFIGS

benchmark_dir = Path(__file__).parent.parent
default_eval_base = (
    Path("/data/KumoMoE/evaluations")
    if Path("/data/KumoMoE").is_dir()
    else benchmark_dir
)

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--result-root",
    type=Path,
    default=default_eval_base / "beyondarena_out",
    help="Directory containing raw BeyondArena model outputs.",
)
parser.add_argument(
    "--output-root",
    type=Path,
    default=default_eval_base / "beyondarena_evals",
    help="Directory where aggregated BeyondArena tables are saved.",
)
args = parser.parse_args()

result_root = args.result_root
output_root = args.output_root

runs = []
for model_config in MODEL_CONFIGS.values():
    result_dir = result_root / f"{model_config.name}-eager" / "outer_model"
    if next(result_dir.rglob("results.pkl"), None) is not None:
        runs.append((model_config, result_dir))

if not runs:
    raise FileNotFoundError(
        f"No BeyondArena results found under {result_root}"
    )

base_context = BeyondArenaContext()
methods = []
for model_config, result_dir in runs:
    output_dir = output_root / model_config.name
    output_dir.mkdir(parents=True, exist_ok=True)

    method_metadata = MethodMetadata.baseline(
        method=model_config.beyondarena_method_name,
        compute="gpu",
        artifact_dir=output_dir / "artifacts",
    )
    processed = EndToEnd.from_path_raw(
        path_raw=result_dir,
        method_metadata=method_metadata,
        task_metadata=base_context.task_metadata_collection,
        backend="native",
    )
    results = processed.get_results(new_result_prefix="[SDM] ")
    results.to_csv(
        output_dir / "method_results_per_split.csv",
        index=False,
    )
    methods.extend(
        processed.to_method_metadata_lst(new_result_prefix="[SDM] ")
    )

context = BeyondArenaContext.from_new_methods(methods)
leaderboard = context.compare(
    output_dir=output_root,
    only_valid_tasks=[method.method for method in methods],
)
website = context.leaderboard_to_website_format(leaderboard)
print(website.to_string(index=False))
