"""Read back the raw feature group from Hopsworks and run basic integrity checks."""

import pandas as pd

from src.store.hopsworks_client import RAW_FG_NAME, RAW_FG_VERSION, get_feature_store

fs = get_feature_store()
fg = fs.get_feature_group(RAW_FG_NAME, version=RAW_FG_VERSION)
df = fg.read().sort_values("time").reset_index(drop=True)

print("Shape:", df.shape)
print("Time range:", df["time"].min(), "->", df["time"].max())

expected = pd.date_range(df["time"].min(), df["time"].max(), freq="h")
missing = expected.difference(pd.DatetimeIndex(df["time"]))
print("Expected hourly rows:", len(expected), "| missing hours:", len(missing))
print("Duplicate timestamps:", df["time"].duplicated().sum())

print("\nNulls per column:")
print(df.isna().sum())