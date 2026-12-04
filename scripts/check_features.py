"""Verify the weather_features feature group after the write."""

import pandas as pd

from src.store.features_store import get_features_feature_group
from src.store.hopsworks_client import get_feature_store


def main():
    fs = get_feature_store()
    df = get_features_feature_group(fs).read()
    df["time"] = pd.to_datetime(df["time"], utc=True)

    print(f"Shape: {df.shape}")
    print(f"Time range: {df['time'].min()} -> {df['time'].max()}")
    print(f"Duplicate (city, time) rows: {df.duplicated(['city', 'time']).sum()}")
    print(f"Rows without target_us_aqi (forecast-only): {df['target_us_aqi'].isna().sum()}")
    print(f"Rows without lag24h feature (first day): {df['us_aqi_lag24h'].isna().sum()}")


if __name__ == "__main__":
    main()