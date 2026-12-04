"""Sanity check for the feature pipeline.

Reads the raw feature group from Hopsworks, runs impute -> features -> targets
and prints a summary so we can verify the dataset before training any model.

Run from the project root:  python -m scripts.test_features
"""

import pandas as pd

from src.features.engineer import build_dataset
from src.store.hopsworks_client import get_feature_store, get_raw_feature_group


def main():
    fs = get_feature_store()
    raw = get_raw_feature_group(fs).read()
    raw["time"] = pd.to_datetime(raw["time"], utc=True)
    print(f"Raw rows read from Hopsworks: {len(raw)}")

    dataset, report = build_dataset(raw)

    print("\n=== Dataset summary ===")
    print(f"Shape: {dataset.shape}")
    print(f"Time range: {dataset['time'].min()} -> {dataset['time'].max()}")

    forecast_only = dataset["target_us_aqi"].isna().sum()
    print(f"Forecast-only rows (no target yet): {forecast_only}")

    rain_rate = dataset["target_rain"].mean()
    print(f"Share of hours with rain (target_rain = 1): {rain_rate:.3%}")

    print("\n=== Imputation report (missing values before/after) ===")
    print(report)

    print("\n=== Sample (last 3 rows with a target) ===")
    cols = ["time", "temperature_2m", "us_aqi", "target_temperature_2m", "target_us_aqi", "target_rain"]
    print(dataset.dropna(subset=["target_us_aqi"])[cols].tail(3).to_string(index=False))


if __name__ == "__main__":
    main()