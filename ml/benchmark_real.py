"""Benchmark the CarValuate modelling approach on REAL used-car listings.

The production model trains on a synthetic dataset (see data/README.md), so its
holdout metrics only show that the pipeline can recover a known generator. This
script answers the harder question: how does the same modelling approach do on
messy, real-world listings, compared with simpler baselines?

Data: ``data/real/quikr_car.csv`` -- ~1,000 Indian used-car listings (prices in
INR) scraped from Quikr; the same file the original Streamlit prototype used.
Its feature set differs from the production schema (no transmission, engine size
or body type), so this is a separate benchmark, not the serving model.

Evaluation: 5-fold cross-validation (shuffled, seeded) after de-duplication, so
an identical listing can never sit in both train and test folds. Hyperparameters
are fixed up front, not tuned on these folds.

Usage:
    uv run --project ../backend python benchmark_real.py [--folds 5] [--seed 42]
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder
from xgboost import XGBRegressor

ML_DIR = Path(__file__).resolve().parent
DATA_PATH = ML_DIR / "data" / "real" / "quikr_car.csv"
RESULTS_PATH = ML_DIR / "real_benchmark.json"

# Listings were scraped in 2020-2021; ages are measured from the newest year seen.
CATEGORICAL = ["company", "model", "fuel_type", "owner", "location"]
NUMERIC = ["year", "kms_driven"]
# Brand words that precede the model name in listing titles.
BRAND_TOKENS = {"suzuki", "benz", "rover", "motors"}
MIN_PRICE_INR = 30_000  # below this the "price" is a booking amount or typo
MIN_CATEGORY_COUNT = 5  # rarer locations / fuels collapse into "Other"

XGB_PARAMS: dict = {
    "n_estimators": 400,
    "learning_rate": 0.05,
    "max_depth": 4,
    "min_child_weight": 3,
    "subsample": 0.9,
    "colsample_bytree": 0.9,
    "tree_method": "hist",
    "n_jobs": 4,
}


def _parse_number(value: object) -> float:
    digits = re.sub(r"[^\d]", "", str(value))
    return float(digits) if digits else np.nan


def _model_from_title(title: str, company: str) -> str:
    """'Maruti Suzuki Wagon R VXI - 2016' -> 'Wagon'."""
    title = re.sub(r"\s*-\s*\d{4}\s*$", "", str(title)).strip()
    tokens = title.split()
    skip = {company.lower(), *BRAND_TOKENS}
    while tokens and tokens[0].lower() in skip:
        tokens.pop(0)
    return tokens[0].title() if tokens else "Unknown"


def _collapse_rare(series: pd.Series, min_count: int = MIN_CATEGORY_COUNT) -> pd.Series:
    counts = series.value_counts()
    rare = counts[counts < min_count].index
    return series.where(~series.isin(rare), "Other")


def load_real_dataset(path: str | Path = DATA_PATH) -> pd.DataFrame:
    """Load and clean the raw Quikr listings into a modelling frame."""
    raw = pd.read_csv(path, index_col=0)
    df = pd.DataFrame(
        {
            "company": raw["Company"].astype(str).str.strip(),
            "fuel_type": raw["Fuel_type"].astype(str).str.strip(),
            "owner": raw["Owner"].fillna("Unknown").astype(str).str.strip(),
            "location": raw["Location"].fillna("Unknown").astype(str).str.strip(),
            "year": pd.to_numeric(raw["Year"], errors="coerce"),
            "kms_driven": raw["Kms_driven"].map(_parse_number),
            "price": raw["Price"].map(_parse_number),
        }
    )
    df["model"] = [
        _model_from_title(title, company)
        for title, company in zip(raw["Name"], df["company"], strict=True)
    ]
    df = df.dropna(subset=["year", "kms_driven", "price"])
    df = df[df["price"] >= MIN_PRICE_INR]
    df["fuel_type"] = _collapse_rare(df["fuel_type"])
    df["location"] = _collapse_rare(df["location"])
    df["year"] = df["year"].astype(int)
    # De-duplicate last, on the final features: the same car re-listed in two
    # small cities becomes identical once cities collapse to "Other", and
    # copies split across CV folds would leak test rows into training.
    return df.drop_duplicates().reset_index(drop=True)


class GroupMedianRegressor(BaseEstimator, RegressorMixin):
    """Baseline: predict the training median price of the car's brand."""

    def __init__(self, column: str = "company") -> None:
        self.column = column

    def fit(self, X: pd.DataFrame, y: pd.Series) -> GroupMedianRegressor:
        self.medians_ = pd.Series(np.asarray(y), index=X.index).groupby(X[self.column]).median()
        self.global_median_ = float(np.median(y))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return X[self.column].map(self.medians_).fillna(self.global_median_).to_numpy()


def _one_hot(columns: list[str]) -> tuple[str, OneHotEncoder, list[str]]:
    return ("categorical", OneHotEncoder(handle_unknown="ignore"), columns)


def build_models(seed: int, reference_year: int) -> dict[str, BaseEstimator]:
    """The three approaches compared, from naive to production-style."""
    linear = Pipeline(
        [
            (
                "preprocessor",
                ColumnTransformer(
                    [
                        _one_hot(["company", "model", "fuel_type"]),
                        ("numeric", "passthrough", NUMERIC),
                    ]
                ),
            ),
            ("regressor", LinearRegression()),
        ]
    )

    def add_age(X: pd.DataFrame) -> np.ndarray:
        return np.column_stack([reference_year - X["year"], X["kms_driven"]])

    xgb = Pipeline(
        [
            (
                "preprocessor",
                ColumnTransformer(
                    [_one_hot(CATEGORICAL), ("numeric", FunctionTransformer(add_age), NUMERIC)],
                    sparse_threshold=0,
                ),
            ),
            (
                "regressor",
                TransformedTargetRegressor(
                    regressor=XGBRegressor(random_state=seed, **XGB_PARAMS),
                    func=np.log1p,
                    inverse_func=np.expm1,
                ),
            ),
        ]
    )
    return {
        "brand_median_baseline": GroupMedianRegressor(),
        "linear_regression_legacy": linear,
        "xgboost_log_target": xgb,
    }


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    ape = np.abs((y_true - y_pred) / y_true)
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "mae_inr": float(mean_absolute_error(y_true, y_pred)),
        "mape": float(np.mean(ape)),
        "median_ape": float(np.median(ape)),
    }


def run_benchmark(df: pd.DataFrame, folds: int = 5, seed: int = 42) -> dict:
    """Cross-validate every model; return mean and std of each metric."""
    X = df[CATEGORICAL + NUMERIC]
    y = df["price"].to_numpy()
    reference_year = int(df["year"].max())
    splitter = KFold(n_splits=folds, shuffle=True, random_state=seed)
    results: dict[str, dict[str, dict[str, float]]] = {}
    for name in build_models(seed, reference_year):
        per_fold = []
        for train_idx, test_idx in splitter.split(X):
            model = build_models(seed, reference_year)[name]
            model.fit(X.iloc[train_idx], y[train_idx])
            per_fold.append(_metrics(y[test_idx], model.predict(X.iloc[test_idx])))
        results[name] = {
            metric: {
                "mean": float(np.mean([fold[metric] for fold in per_fold])),
                "std": float(np.std([fold[metric] for fold in per_fold])),
            }
            for metric in per_fold[0]
        }
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    df = load_real_dataset()
    results = run_benchmark(df, folds=args.folds, seed=args.seed)
    report = {
        "dataset": str(DATA_PATH.relative_to(ML_DIR)),
        "rows_after_cleaning": len(df),
        "folds": args.folds,
        "seed": args.seed,
        "generated_at": datetime.now(UTC).isoformat(),
        "results": results,
    }
    RESULTS_PATH.write_text(json.dumps(report, indent=2) + "\n")

    print(f"{len(df)} listings, {args.folds}-fold CV (mean ± std)\n")
    print(f"{'model':28} {'R2':>15} {'MAE (INR)':>20} {'MAPE':>15} {'median APE':>12}")
    for name, m in results.items():
        print(
            f"{name:28} {m['r2']['mean']:>8.3f} ± {m['r2']['std']:.3f}"
            f" {m['mae_inr']['mean']:>11,.0f} ± {m['mae_inr']['std']:>6,.0f}"
            f" {m['mape']['mean']:>8.1%} ± {m['mape']['std']:.1%}"
            f" {m['median_ape']['mean']:>11.1%}"
        )
    print(f"\nWrote {RESULTS_PATH.relative_to(ML_DIR.parent)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
