"""Build the engineered dataset from weather_raw and store it in weather_features.

Only rows that already have their 24h-ahead target are stored (insert-only design).

Run from the project root:  python -m scripts.build_features
"""

import pandas as pd

from src.features.engineer import build_dataset
from src.store.features_store import insert_features
from src.store.hopsworks_client import get_feature_store, get_raw_feature_group


def main():
    fs = get_feature_store()
    raw = get_raw_feature_group(fs).read()
    raw["time"] = pd.to_datetime(raw["time"], utc=True)
    print(f"Raw rows: {len(raw)}")

    dataset, _ = build_dataset(raw)
    dataset = dataset.dropna(subset=["target_us_aqi"])
    print(f"Engineered dataset shape (labelled rows only): {dataset.shape}")

    insert_features(dataset)
    print("Done: dataset written to feature group 'weather_features' (v1).")


if __name__ == "__main__":
    main()