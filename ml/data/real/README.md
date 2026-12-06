# ml/data/real

## Provenance

`quikr_car.csv`: 1,032 raw used-car listings scraped from Quikr Cars (India),
prices in INR, collected around 2020–2021. It is the same file the original
Streamlit prototype trained on (`legacy/Quikr_car.csv`), copied here so the
maintained ML code does not depend on `legacy/`.

The licence of the scraped data is unknown. It is used only for the offline
benchmark in `../../benchmark_real.py`, never for the served model. Do not
redistribute it as a product dataset.

## Raw columns

`Name` (listing title, includes the model), `Label` (listing tier),
`Location`, `Price` (e.g. `₹3,80,000`), `Kms_driven` (e.g. `35,056 kms`),
`Fuel_type`, `Owner` (missing for ~28% of rows), `Year`, `Company`.

Cleaning (prices, kilometres, model-from-title, rare-category collapsing,
de-duplication) is in `load_real_dataset()` and covered by
`../../test_benchmark_real.py`.
