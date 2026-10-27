"""Generate the synthetic-but-realistic used-car dataset for CarValuate.

Usage:
    uv run --project ../../backend python generate_dataset.py [--rows 8000] [--seed 42] [--output cars.csv]

The output is fully deterministic for a given seed.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from schema import BODY_TYPES, FUEL_TYPES, MODEL_CATALOG, REFERENCE_YEAR

DEFAULT_ROWS = 8000
DEFAULT_SEED = 42
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "cars.csv"

LUXURY_MAKES = {"BMW", "Mercedes-Benz", "Audi"}
MAINSTREAM_MAKE_WEIGHT = 1.35
LUXURY_MAKE_WEIGHT = 0.65
BODY_SWITCH_PROBABILITY = 0.12

YEAR_MIN = 2000
YEAR_MAX = REFERENCE_YEAR - 1
ANNUAL_MILEAGE = 12000

FUEL_DEPRECIATION_RATES = {
    "Petrol": 0.885,
    "Diesel": 0.895,
    "Hybrid": 0.878,
    "Electric": 0.845,
}
DEPRECIATION_FLOOR = 0.05
BODY_FACTORS = {
    "Sedan": 1.00,
    "SUV": 1.04,
    "Hatchback": 0.96,
    "Coupe": 1.02,
    "Pickup": 1.05,
}
MANUAL_TRANSMISSION_FACTOR_MAINSTREAM = 0.96
MANUAL_TRANSMISSION_FACTOR_LUXURY = 0.92
MILEAGE_ELASTICITY = -0.12
MILEAGE_RATIO_CLIP = (0.35, 3.0)
ENGINE_ELASTICITY = 0.18
OWNER_DISCOUNT = 0.97
NOISE_SIGMA = 0.035
PRICE_FLOOR = 300


def _make_weights() -> dict[str, float]:
    weights = {}
    for make in MODEL_CATALOG:
        weights[make] = LUXURY_MAKE_WEIGHT if make in LUXURY_MAKES else MAINSTREAM_MAKE_WEIGHT
    return weights


def _sample_fuel_weights(make: str, year: int) -> dict[str, float]:
    if make in LUXURY_MAKES:
        weights = {"Petrol": 0.45, "Diesel": 0.25, "Hybrid": 0.18, "Electric": 0.12}
    else:
        weights = {"Petrol": 0.60, "Diesel": 0.22, "Hybrid": 0.11, "Electric": 0.07}
    ev_boost = 0.010 * max(0, year - 2014)
    weights["Electric"] += ev_boost
    weights["Petrol"] = max(0.10, weights["Petrol"] - ev_boost)
    total = sum(weights.values())
    return {fuel: weight / total for fuel, weight in weights.items()}


def _base_engine(base_price: float) -> float:
    return round(1.5 + base_price * 4e-5, 1)


def _trim_factors(seed: int = 123) -> dict[tuple[str, str], float]:
    rng = np.random.default_rng(seed)
    factors: dict[tuple[str, str], float] = {}
    for make, models in MODEL_CATALOG.items():
        for model in models:
            factors[(make, model)] = float(rng.lognormal(mean=0.0, sigma=0.05))
    return factors


def generate_dataset(rows: int = DEFAULT_ROWS, seed: int = DEFAULT_SEED) -> pd.DataFrame:
    """Generate a reproducible synthetic used-car listing dataset."""
    rng = np.random.default_rng(seed)
    trim_factors = _trim_factors()
    make_names = list(MODEL_CATALOG)
    make_weights = np.array([_make_weights()[make] for make in make_names])
    make_weights = make_weights / make_weights.sum()

    years = np.arange(YEAR_MIN, YEAR_MAX + 1)
    year_weights = 1.0 + 0.06 * (years - YEAR_MIN)
    year_weights = year_weights / year_weights.sum()
    body_types = sorted(BODY_TYPES)

    records: list[dict] = []
    for _ in range(rows):
        make = rng.choice(make_names, p=make_weights)
        model = str(rng.choice(list(MODEL_CATALOG[make])))
        catalog_body, base_price = MODEL_CATALOG[make][model]
        body = catalog_body if rng.random() > BODY_SWITCH_PROBABILITY else str(rng.choice(body_types))

        year = int(rng.choice(years, p=year_weights))
        age = REFERENCE_YEAR - year

        fuel_weights = _sample_fuel_weights(make, year)
        fuel = str(rng.choice(sorted(FUEL_TYPES), p=[fuel_weights[f] for f in sorted(FUEL_TYPES)]))

        auto_probability = min(0.92, 0.45 + 0.02 * (year - YEAR_MIN) + (0.25 if make in LUXURY_MAKES else 0.0))
        transmission = "Automatic" if rng.random() < auto_probability else "Manual"

        base_engine = _base_engine(base_price)
        if fuel == "Electric":
            engine_capacity = round(float(rng.uniform(1.0, 2.0)), 1)
        elif fuel == "Hybrid":
            engine_capacity = round(max(1.0, base_engine - 0.3 + rng.normal(0.0, 0.15)), 1)
        else:
            engine_capacity = round(float(np.clip(base_engine + rng.normal(0.0, 0.25), 1.0, 5.5)), 1)

        mileage_scale = 0.85 if fuel == "Electric" else 1.0
        mileage = float(
            np.clip(rng.lognormal(mean=np.log(ANNUAL_MILEAGE * age * mileage_scale), sigma=0.30), 150, 380000)
        )

        owner_count = int(np.clip(1 + age // 6 + rng.integers(0, 2), 1, 5))

        depreciation = FUEL_DEPRECIATION_RATES[fuel] ** age + DEPRECIATION_FLOOR
        mileage_ratio = float(np.clip(mileage / (ANNUAL_MILEAGE * age), *MILEAGE_RATIO_CLIP))
        mileage_factor = mileage_ratio ** MILEAGE_ELASTICITY
        owner_factor = OWNER_DISCOUNT ** (owner_count - 1)
        engine_factor = (engine_capacity / base_engine) ** ENGINE_ELASTICITY
        transmission_factor = (
            1.0
            if transmission == "Automatic"
            else (MANUAL_TRANSMISSION_FACTOR_LUXURY if make in LUXURY_MAKES else MANUAL_TRANSMISSION_FACTOR_MAINSTREAM)
        )
        noise = rng.lognormal(mean=0.0, sigma=NOISE_SIGMA)

        price = (
            base_price
            * trim_factors[(make, model)]
            * depreciation
            * mileage_factor
            * owner_factor
            * engine_factor
            * BODY_FACTORS[body]
            * transmission_factor
            * noise
        )
        price = max(round(price), PRICE_FLOOR)

        records.append(
            {
                "make": make,
                "model": model,
                "year": year,
                "mileage": int(round(mileage)),
                "fuel_type": fuel,
                "transmission": transmission,
                "engine_capacity": engine_capacity,
                "owner_count": owner_count,
                "body_type": body,
                "price": price,
            }
        )

    return pd.DataFrame(records)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate the synthetic used-car dataset")
    parser.add_argument("--rows", type=int, default=DEFAULT_ROWS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)

    df = generate_dataset(rows=args.rows, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"Wrote {len(df)} rows to {args.output} (seed={args.seed})")
    print(df["price"].describe().to_string())


if __name__ == "__main__":
    main()
