"""Hourly pipeline: fetch the latest data, update raw, append new labelled features.

Steps:
  1. Fetch the last PAST_DAYS days of hourly data from Open-Meteo.
  2. Upsert them into the raw feature group (weather_raw).
  3. Rebuild features from the full raw history and append ONLY the rows that are
     not yet in weather_features and already have their 24h-ahead target.

weather_features is insert-only: a row is written once, when its target becomes
known. Updating existing rows fails on the hosted Hopsworks (Hudi timestamp
merge error), so rows without a target are never stored. The latest rows
(needed for forecasting) are computed on the fly from raw data.
"""

import time

import pandas as pd

from src.config import CITY
from src.features.engineer import build_dataset
from src.ingestion.open_meteo import fetch_recent
from src.store.features_store import get_features_feature_group, insert_features
from src.store.hopsworks_client import get_feature_store, get_raw_feature_group, insert_raw

PAST_DAYS = 7
LABEL_COL = "target_us_aqi"


def _retry(step_name, func, attempts=3, wait=90):
    """Run `func`, retrying on any error (Hopsworks occasionally fails transiently)."""
    for attempt in range(1, attempts + 1):
        try:
            return func()
        except Exception as exc:
            if attempt == attempts:
                raise
            print(f"[{step_name}] failed ({exc.__class__.__name__}: {exc}); "
                  f"retry {attempt}/{attempts - 1} in {wait}s")
            time.sleep(wait)


def _append_new_features():
    """Rebuild the dataset from raw history and append rows not stored yet."""
    fs = get_feature_store()
    raw = get_raw_feature_group(fs).read()
    raw["time"] = pd.to_datetime(raw["time"], utc=True)
    raw = raw.drop_duplicates(subset=["city", "time"], keep="last")

    dataset, _ = build_dataset(raw)
    labelled = dataset.dropna(subset=[LABEL_COL])

    stored = get_features_feature_group(fs).read()
    stored_max = pd.to_datetime(stored["time"], utc=True).max()
    new_rows = labelled[labelled["time"] > stored_max]
    if new_rows.empty:
        return len(raw), 0, stored_max
    insert_features(new_rows)
    return len(raw), len(new_rows), new_rows["time"].max()


def run_hourly():
    """Run the full hourly update and print a short summary."""
    print("Step 1/3: fetching latest data from Open-Meteo")
    recent = _retry("fetch", lambda: fetch_recent(PAST_DAYS), wait=30)
    recent.insert(0, "city", CITY.lower())
    print(f"  fetched {len(recent)} rows ({recent['time'].min()} -> {recent['time'].max()})")

    print("Step 2/3: upserting into weather_raw")
    _retry("raw insert", lambda: insert_raw(recent))

    print("Step 3/3: appending new labelled rows to weather_features")
    raw_rows, added, latest = _retry("feature append", _append_new_features)
    print(f"  raw rows: {raw_rows} | feature rows added: {added} | latest stored hour: {latest}")
    print("Hourly update finished.")