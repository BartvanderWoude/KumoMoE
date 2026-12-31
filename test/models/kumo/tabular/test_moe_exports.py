# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable
from typing import Literal

import pytest
import torch

import sdm.models as models_pkg
import sdm.models.kumo as kumo_pkg
import sdm.models.kumo.tabular as kumo_tabular_pkg
from sdm import CategoricalTensor, Stype, TableTensor
from sdm.models import KumoTabular, KumoTabularMoE
from sdm.models.kumo import KumoTabularMoE as KumoMoEFromKumo
from sdm.models.kumo.tabular import KumoTabularMoE as KumoMoEFromTabular
from sdm.models.kumo.tabular import (
    estimate_fit_batch_size,
    estimate_predict_batch_size,
)
from sdm.models.kumo.tabular.moe import (
    KumoTabularMoE as KumoMoECanonical,
)


def _context(
    num_columns: int,
    num_classes: int,
) -> tuple[TableTensor, TableTensor]:
    x = TableTensor.from_tensor(torch.empty(1000, num_columns, device="meta"))
    if not num_classes:
        return x, TableTensor.from_tensor(torch.empty(1000, 1, device="meta"))
    y = TableTensor(
        columns={Stype.categorical: ["target"]},
        categorical=CategoricalTensor(
            code=torch.empty(1000, 1, dtype=torch.int64, device="meta"),
            categories=(torch.arange(num_classes),),
        ),
    )
    return x, y


def _min_budget_for_capacity(
    estimator_fn: Callable[[int], int],
    target_capacity: int,
) -> int:
    lo = 0
    hi = 1
    while estimator_fn(hi) < target_capacity:
        hi *= 2
    while lo < hi:
        mid = (lo + hi) // 2
        if estimator_fn(mid) >= target_capacity:
            hi = mid
        else:
            lo = mid + 1
    return lo


def test_public_exports_and_all_ordering() -> None:
    assert KumoTabularMoE is KumoMoECanonical
    assert KumoMoEFromKumo is KumoTabularMoE
    assert KumoMoEFromTabular is KumoTabularMoE
    assert issubclass(KumoTabularMoE, KumoTabular)

    assert models_pkg.KumoTabularMoE is KumoTabularMoE
    assert kumo_pkg.KumoTabularMoE is KumoTabularMoE
    assert kumo_tabular_pkg.KumoTabularMoE is KumoTabularMoE

    for pkg in (kumo_tabular_pkg, kumo_pkg, models_pkg):
        assert "KumoTabular" in pkg.__all__
        assert "KumoTabularMoE" in pkg.__all__
        dense_index = pkg.__all__.index("KumoTabular")
        moe_index = pkg.__all__.index("KumoTabularMoE")
        assert moe_index == dense_index + 1


@pytest.mark.parametrize(
    ("size", "num_classes", "num_columns"),
    [
        ("small", 0, 30),
        ("small", 5, 30),
        ("small", 15, 30),
        ("medium", 3, 30),
        ("medium", 25, 30),
        ("large", 0, 100),
    ],
)
def test_moe_estimate_batch_sizes_valid_capacities(
    size: Literal["small", "medium", "large"],
    num_classes: int,
    num_columns: int,
) -> None:
    task: Literal["classification", "regression"] = (
        "classification" if num_classes else "regression"
    )
    model = KumoTabularMoE(
        task=task,
        size=size,
        pretrained=False,
        device="meta",
    )
    x, y = _context(num_columns, num_classes)

    fit_size = estimate_fit_batch_size(
        model,
        x,
        y,
        memory_budget=2**30,
        num_estimators=16,
    )
    assert fit_size >= 1
    assert fit_size <= 16

    query_size = estimate_predict_batch_size(
        model=model,
        x=x,
        y=y,
        memory_budget=2**30,
        num_estimators=16,
        estimator_batch_size=4,
    )
    assert query_size >= 1


@pytest.mark.parametrize("num_classes", [0, 5, 15])
def test_moe_estimate_batch_size_bounds(num_classes: int) -> None:
    task: Literal["classification", "regression"] = (
        "classification" if num_classes else "regression"
    )
    model = KumoTabularMoE(
        task=task,
        pretrained=False,
        device="meta",
    )
    x, y = _context(30, num_classes)

    assert (
        estimate_fit_batch_size(
            model,
            x,
            y,
            memory_budget=0,
            num_estimators=16,
        )
        == 1
    )
    assert (
        estimate_predict_batch_size(
            model,
            x,
            y,
            memory_budget=0,
            num_estimators=16,
        )
        == 1
    )
    assert (
        estimate_fit_batch_size(
            model,
            x,
            y,
            memory_budget=2**60,
            num_estimators=16,
        )
        == 16
    )


@pytest.mark.parametrize("num_classes", [0, 5, 15])
def test_moe_workspace_exceeds_dense_at_boundary_budgets(
    num_classes: int,
) -> None:
    task: Literal["classification", "regression"] = (
        "classification" if num_classes else "regression"
    )
    dense = KumoTabular(
        task=task,
        size="small",
        pretrained=False,
        device="meta",
    )
    moe_k1 = KumoTabularMoE(
        task=task,
        size="small",
        moe_layers=(11,),
        num_routed_experts=8,
        top_k=1,
        pretrained=False,
        device="meta",
    )
    moe_k2 = KumoTabularMoE(
        task=task,
        size="small",
        num_routed_experts=8,
        top_k=2,
        pretrained=False,
        device="meta",
    )
    x, y = _context(30, num_classes)

    dense_fit_budget = _min_budget_for_capacity(
        lambda budget: estimate_fit_batch_size(
            dense,
            x,
            y,
            memory_budget=budget,
            num_estimators=16,
        ),
        target_capacity=2,
    )
    moe_k1_fit_budget = _min_budget_for_capacity(
        lambda budget: estimate_fit_batch_size(
            moe_k1,
            x,
            y,
            memory_budget=budget,
            num_estimators=16,
        ),
        target_capacity=2,
    )
    moe_k2_fit_budget = _min_budget_for_capacity(
        lambda budget: estimate_fit_batch_size(
            moe_k2,
            x,
            y,
            memory_budget=budget,
            num_estimators=16,
        ),
        target_capacity=2,
    )

    assert moe_k1_fit_budget > dense_fit_budget
    assert moe_k2_fit_budget > moe_k1_fit_budget
    assert (
        estimate_fit_batch_size(
            dense,
            x,
            y,
            memory_budget=dense_fit_budget,
            num_estimators=16,
        )
        == 2
    )
    assert (
        estimate_fit_batch_size(
            moe_k1,
            x,
            y,
            memory_budget=dense_fit_budget,
            num_estimators=16,
        )
        == 1
    )
    assert (
        estimate_fit_batch_size(
            moe_k2,
            x,
            y,
            memory_budget=moe_k1_fit_budget,
            num_estimators=16,
        )
        == 1
    )

    dense_pred_1gib = estimate_predict_batch_size(
        model=dense,
        x=x,
        y=y,
        memory_budget=2**30,
        num_estimators=16,
        estimator_batch_size=4,
    )
    moe_k1_pred_1gib = estimate_predict_batch_size(
        model=moe_k1,
        x=x,
        y=y,
        memory_budget=2**30,
        num_estimators=16,
        estimator_batch_size=4,
    )
    moe_k2_pred_1gib = estimate_predict_batch_size(
        model=moe_k2,
        x=x,
        y=y,
        memory_budget=2**30,
        num_estimators=16,
        estimator_batch_size=4,
    )
    assert moe_k1_pred_1gib < dense_pred_1gib
    assert moe_k2_pred_1gib < moe_k1_pred_1gib

    dense_pred_budget = _min_budget_for_capacity(
        lambda budget: estimate_predict_batch_size(
            model=dense,
            x=x,
            y=y,
            memory_budget=budget,
            num_estimators=16,
            estimator_batch_size=4,
        ),
        target_capacity=2,
    )
    moe_k1_pred_budget = _min_budget_for_capacity(
        lambda budget: estimate_predict_batch_size(
            model=moe_k1,
            x=x,
            y=y,
            memory_budget=budget,
            num_estimators=16,
            estimator_batch_size=4,
        ),
        target_capacity=2,
    )
    moe_k2_pred_budget = _min_budget_for_capacity(
        lambda budget: estimate_predict_batch_size(
            model=moe_k2,
            x=x,
            y=y,
            memory_budget=budget,
            num_estimators=16,
            estimator_batch_size=4,
        ),
        target_capacity=2,
    )

    assert moe_k1_pred_budget > dense_pred_budget
    assert moe_k2_pred_budget > moe_k1_pred_budget
    assert (
        estimate_predict_batch_size(
            model=dense,
            x=x,
            y=y,
            memory_budget=dense_pred_budget,
            num_estimators=16,
            estimator_batch_size=4,
        )
        == 2
    )
    assert (
        estimate_predict_batch_size(
            model=moe_k1,
            x=x,
            y=y,
            memory_budget=dense_pred_budget,
            num_estimators=16,
            estimator_batch_size=4,
        )
        == 1
    )
    assert (
        estimate_predict_batch_size(
            model=moe_k2,
            x=x,
            y=y,
            memory_budget=moe_k1_pred_budget,
            num_estimators=16,
            estimator_batch_size=4,
        )
        == 1
    )
