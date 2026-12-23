"""Hopsworks helpers for the engineered feature group (weather_features)."""

import pandas as pd

from src.store.hopsworks_client import get_feature_store, insert_checked

FEATURES_FG_NAME = "weather_features"
FEATURES_FG_VERSION = 1
KEY_COLS = ["city", "time"]


def get_features_feature_group(fs):
    """Get or create the engineered feature group (HUDI, upsert on city + time)."""
    return fs.get_or_create_feature_group(
        name=FEATURES_FG_NAME,
        version=FEATURES_FG_VERSION,
        description="Engineered features and 24h-ahead targets for Karachi",
        primary_key=KEY_COLS,
        event_time="time",
        online_enabled=False,
        time_travel_format="HUDI",
    )


def insert_features(df):
    """Cast numeric columns to float64 and upsert the dataset into Hopsworks."""
    df = df.copy()
    df["time"] = pd.to_datetime(df["time"], utc=True)
    for col in df.columns:
        if col not in KEY_COLS and pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].astype("float64")
    fs = get_feature_store()
    fg = get_features_feature_group(fs)
    insert_checked(fg, df, "weather_features")
    return fg