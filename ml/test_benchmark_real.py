"""Fast checks for the real-data benchmark's cleaning and evaluation code."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from benchmark_real import (
    MIN_PRICE_INR,
    GroupMedianRegressor,
    _model_from_title,
    _parse_number,
    load_real_dataset,
    run_benchmark,
)


@pytest.mark.parametrize(
    ("title", "company", "expected"),
    [
        ("Maruti Suzuki Wagon R VXI BS IV - 2016", "Maruti", "Wagon"),
        ("Hyundai Creta 1.6 SX PLUS AUTO PETROL - 2018", "Hyundai", "Creta"),
        ("Mercedes Benz GLE 350d - 2017", "Mercedes", "Gle"),
        ("Hyundai -", "Hyundai", "-"),
        ("Tata", "Tata", "Unknown"),
    ],
)
def test_model_from_title(title: str, company: str, expected: str) -> None:
    assert _model_from_title(title, company) == expected


def test_parse_number_handles_indian_grouping() -> None:
    assert _parse_number("₹13,50,000") == 1_350_000
    assert _parse_number("1,35,000 kms ") == 135_000
    assert np.isnan(_parse_number("Ask For Price"))


def test_cleaned_dataset_is_model_ready() -> None:
    df = load_real_dataset()
    assert len(df) > 900
    assert not df.duplicated().any()
    assert df["price"].min() >= MIN_PRICE_INR
    assert not df[["year", "kms_driven", "price"]].isna().any().any()
    assert df["year"].between(1990, 2030).all()


def test_group_median_baseline_falls_back_to_global_median() -> None:
    X = pd.DataFrame({"company": ["A", "A", "B"]})
    model = GroupMedianRegressor().fit(X, pd.Series([1.0, 3.0, 10.0]))
    predictions = model.predict(pd.DataFrame({"company": ["A", "B", "Unseen"]}))
    assert predictions.tolist() == [2.0, 10.0, 3.0]


def test_benchmark_reports_every_model_and_metric() -> None:
    df = load_real_dataset().sample(200, random_state=0).reset_index(drop=True)
    results = run_benchmark(df, folds=2, seed=0)
    assert set(results) == {
        "brand_median_baseline",
        "linear_regression_legacy",
        "xgboost_log_target",
    }
    for metrics in results.values():
        assert set(metrics) == {"r2", "mae_inr", "mape", "median_ape"}
