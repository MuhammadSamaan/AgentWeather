import time

import pandas as pd

from src.config import AIR_VARS, CITY
from src.features.engineer import build_dataset
from src.ingestion.cross_check import log_source_check
from src.ingestion.open_meteo import fetch_recent
from src.ingestion.openweather import fetch_fallback
from src.store.features_store import get_features_feature_group, insert_features
from src.store.hopsworks_client import get_feature_store, get_raw_feature_group, insert_raw

PAST_DAYS = 7
LABEL_COL = "target_us_aqi"


def _retry(step_name, func, attempts=3, wait=90):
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


def _complete_from_history(row):
    raw = get_raw_feature_group(get_feature_store()).read()
    raw["time"] = pd.to_datetime(raw["time"], utc=True)
    raw = raw.sort_values("time")
    last = raw.iloc[-1]
    for column in AIR_VARS:
        if column != "uv_index":
            row[column] = float(last[column])
    same_hour = raw[raw["time"] == row["time"].iloc[0] - pd.Timedelta(hours=24)]
    row["uv_index"] = float((same_hour if not same_hour.empty else raw.tail(1))["uv_index"].iloc[0])
    return row


def _fetch_latest():
    try:
        return _retry("fetch", lambda: fetch_recent(PAST_DAYS), wait=30)
    except Exception as exc:
        print(f"Open-Meteo is unavailable ({exc.__class__.__name__}); using the OpenWeather fallback "
              "for the weather fields of the current hour. Air-quality fields repeat the last stored "
              "Open-Meteo values (OpenWeather uses a different scale) and UV index is copied from "
              "the same hour yesterday. Open-Meteo overwrites this row on the next successful run.")
        return _complete_from_history(fetch_fallback())


def run_hourly():
    print("Step 1/3: fetching latest data from Open-Meteo")
    recent = _fetch_latest()
    recent.insert(0, "city", CITY.lower())
    print(f"  fetched {len(recent)} rows ({recent['time'].min()} -> {recent['time'].max()})")
    log_source_check(recent.iloc[-1])

    print("Step 2/3: upserting into weather_raw")
    _retry("raw insert", lambda: insert_raw(recent))

    print("Step 3/3: appending new labelled rows to weather_features")
    raw_rows, added, latest = _retry("feature append", _append_new_features)
    print(f"  raw rows: {raw_rows} | feature rows added: {added} | latest stored hour: {latest}")
    print("Hourly update finished.")