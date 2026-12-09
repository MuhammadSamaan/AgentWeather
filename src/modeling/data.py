"""Dataset loading and chronological train / validation / test split."""

from pathlib import Path

import pandas as pd

CACHE_PATH = Path("data/weather_features.parquet")

# Chronological split (UTC). Never shuffle a time series.
VAL_START = pd.Timestamp("2025-07-01", tz="UTC")
TEST_START = pd.Timestamp("2026-01-01", tz="UTC")
GAP_HOURS = 24  # targets look 24 h ahead, so keep a 24 h gap between splits

REGRESSION_TARGETS = [
    "target_us_aqi",
    "target_temperature_2m",
    "target_precipitation",
    "target_relative_humidity_2m",
    "target_uv_index",
    "target_wind_speed_10m",
    "target_wind_direction_10m",
]
CLASSIFICATION_TARGET = "target_rain"


def load_features(refresh=False):
    """Return the engineered dataset; read Hopsworks once and cache it locally."""
    if CACHE_PATH.exists() and not refresh:
        return pd.read_parquet(CACHE_PATH)

    from src.store.features_store import get_features_feature_group
    from src.store.hopsworks_client import get_feature_store

    df = get_features_feature_group(get_feature_store()).read()
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df.drop_duplicates(subset=["city", "time"]).sort_values("time").reset_index(drop=True)
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(CACHE_PATH, index=False)
    return df


def feature_columns(df):
    """All model inputs: everything except identifiers and targets."""
    return [c for c in df.columns if c not in ("city", "time") and not c.startswith("target_")]


def time_split(df):
    """Split into (train, validation, test) with a gap so no target peeks into the next split."""
    gap = pd.Timedelta(hours=GAP_HOURS)
    train = df[df["time"] < VAL_START - gap]
    val = df[(df["time"] >= VAL_START) & (df["time"] < TEST_START - gap)]
    test = df[df["time"] >= TEST_START]
    return train, val, test