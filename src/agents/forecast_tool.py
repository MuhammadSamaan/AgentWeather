"""Forecast tool: build the freshest feature row from raw data and predict 24 h ahead.

Shared by the Forecast agent, the Alert agent and the dashboard.
"""
import os
from pathlib import Path

import hopsworks
import joblib
import pandas as pd
from src.config import CITY
from src.ingestion.open_meteo import fetch_recent
from dotenv import load_dotenv

from src.features.engineer import build_dataset
from src.modeling.final_models import predict_bundle
from src.store.hopsworks_client import get_feature_store, get_raw_feature_group

LOCAL_BUNDLE = Path("models/weather_bundle.joblib")
MODEL_NAME = "agentweather_bundle"
HISTORY_DAYS = 30  # enough for the 168 h lags and rolling windows
LOCAL_TZ = "Asia/Karachi"

OUTPUT_NAMES = {
    "target_us_aqi": "aqi",
    "target_temperature_2m": "temperature_c",
    "target_precipitation": "precipitation_mm",
    "target_relative_humidity_2m": "humidity_pct",
    "target_uv_index": "uv_index",
    "target_wind_speed_10m": "wind_speed_kmh",
    "target_wind_direction_10m": "wind_direction_deg",
}


def load_bundle():
    """Load the model bundle from disk, or download the latest version from the registry."""
    if LOCAL_BUNDLE.exists():
        return joblib.load(LOCAL_BUNDLE)
    load_dotenv()
    project = hopsworks.login(host=os.environ["HOPSWORKS_HOST"],
                              project=os.environ["HOPSWORKS_PROJECT"],
                              api_key_value=os.environ["HOPSWORKS_API_KEY"])
    registry = project.get_model_registry()
    latest = max(registry.get_models(MODEL_NAME), key=lambda m: m.version)
    return joblib.load(Path(latest.download()) / LOCAL_BUNDLE.name)


def load_model_info():
    """Return version, registration time and version count of the latest registered model."""
    load_dotenv()
    project = hopsworks.login(host=os.environ["HOPSWORKS_HOST"],
                              project=os.environ["HOPSWORKS_PROJECT"],
                              api_key_value=os.environ["HOPSWORKS_API_KEY"])
    models = project.get_model_registry().get_models(MODEL_NAME)
    latest = max(models, key=lambda m: m.version)

    created = getattr(latest, "created", None)
    try:  # Hopsworks returns epoch milliseconds
        registered = pd.to_datetime(int(created), unit="ms", utc=True).strftime("%Y-%m-%d %H:%M")
    except (TypeError, ValueError):
        registered = str(created or "")
    return {"version": latest.version, "registered": registered, "n_versions": len(models)}


def load_recent_raw():
    """Stored raw data plus a live Open-Meteo fetch, deduplicated, last HISTORY_DAYS days."""
    raw = get_raw_feature_group(get_feature_store()).read()
    raw["time"] = pd.to_datetime(raw["time"], utc=True)

        # The live fetch is a bonus: if Open-Meteo refuses (e.g. rate limit on shared cloud IPs),
    # fall back to the stored raw data only.
    try:
        live = fetch_recent(7)
        live.insert(0, "city", CITY.lower())
        live["time"] = pd.to_datetime(live["time"], utc=True)
        raw = pd.concat([raw, live[raw.columns.intersection(live.columns)]], ignore_index=True)
    except Exception as exc:
        print(f"Live fetch failed ({type(exc).__name__}); using stored raw data only")

    raw = raw.drop_duplicates(subset=["city", "time"], keep="last").sort_values("time")
    return raw[raw["time"] >= raw["time"].max() - pd.Timedelta(days=HISTORY_DAYS)]


def latest_feature_row(raw=None):
    """Return the newest hour (features only, no label yet) built from recent raw data."""
    raw = load_recent_raw() if raw is None else raw
    dataset, _ = build_dataset(raw)
    return dataset.sort_values("time").tail(1)


def get_latest_forecast(bundle=None, raw=None):
    """Return the 24 h ahead forecast issued from the newest available hour."""
    bundle = bundle or load_bundle()
    row = latest_feature_row(raw)
    missing = set(bundle["features"]) - set(row.columns)
    if missing:
        raise ValueError(f"Feature row is missing columns: {sorted(missing)[:5]}")

    pred = predict_bundle(bundle, row).iloc[0]
    issued = row["time"].iloc[0]
    return {
        "issued_from_utc": str(issued),
        "issued_from_local": str(issued.tz_convert(LOCAL_TZ)),
        "forecast_for_local": str((issued + pd.Timedelta(hours=24)).tz_convert(LOCAL_TZ)),
        "forecast": {OUTPUT_NAMES[t]: round(float(pred[t]), 2) for t in OUTPUT_NAMES},
        "rain_probability": round(float(pred["rain_probability"]), 3),
        "rain_expected": bool(pred["rain_expected"]),
        "current": {"aqi": round(float(row["us_aqi"].iloc[0]), 1),
                    "temperature_c": round(float(row["temperature_2m"].iloc[0]), 1)},
    }

def load_model_info():
    """Return version, registration time and version count of the latest registered model."""
    load_dotenv()
    project = hopsworks.login(host=os.environ["HOPSWORKS_HOST"],
                              project=os.environ["HOPSWORKS_PROJECT"],
                              api_key_value=os.environ["HOPSWORKS_API_KEY"])
    models = project.get_model_registry().get_models(MODEL_NAME)
    latest = max(models, key=lambda m: m.version)
    return {
        "version": latest.version,
        "registered": str(getattr(latest, "created", "") or ""),
        "n_versions": len(models),
    }