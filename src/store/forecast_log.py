import time

import pandas as pd

from src.store.hopsworks_client import get_feature_store, insert_checked

LOG_FG_NAME = "forecast_log"
LOG_FG_VERSION = 1
KEY_COLS = ["city", "issued_from"]

# Forecast columns stored per row (names match the forecast tool's output).
FORECAST_COLS = [
    "aqi",
    "temperature_c",
    "precipitation_mm",
    "humidity_pct",
    "uv_index",
    "wind_speed_kmh",
    "wind_direction_deg",
    "rain_probability",
]


def get_log_feature_group(fs):
    return fs.get_or_create_feature_group(
        name=LOG_FG_NAME,
        version=LOG_FG_VERSION,
        description="24h-ahead forecasts issued by the model, one row per issue hour (UTC).",
        primary_key=KEY_COLS,
        event_time="issued_from",
        online_enabled=False,
        time_travel_format="HUDI",
    )


def read_log():
    fs = get_feature_store()
    try:
        df = get_log_feature_group(fs).read()
    except Exception as exc:  # a brand-new, still empty feature group may not be readable
        print(f"Forecast log not readable yet ({exc.__class__.__name__}); treating it as empty")
        return pd.DataFrame(columns=KEY_COLS + ["forecast_for"] + FORECAST_COLS)
    df["issued_from"] = pd.to_datetime(df["issued_from"], utc=True)
    df["forecast_for"] = pd.to_datetime(df["forecast_for"], utc=True)
    return df.sort_values("issued_from").reset_index(drop=True)


def append_forecast(row):
    existing = read_log()
    if not existing.empty and (existing["issued_from"] == row["issued_from"]).any():
        return False

    df = pd.DataFrame([row])
    df["issued_from"] = pd.to_datetime(df["issued_from"], utc=True)
    df["forecast_for"] = pd.to_datetime(df["forecast_for"], utc=True)
    for col in FORECAST_COLS:
        df[col] = df[col].astype("float64")

    fs = get_feature_store()
    fg = get_log_feature_group(fs)
    try:
        insert_checked(fg, df, "forecast_log")
    except Exception as exc:
        print(f"forecast_log insert failed once ({exc.__class__.__name__}); retrying in 60 seconds")
        time.sleep(60)
        insert_checked(fg, df, "forecast_log")
    return True
    

def compare_with_actuals(log, raw):
    obs = raw.drop_duplicates(subset=["city", "time"]).set_index("time")
    pairs = {"aqi": "us_aqi", "temperature_c": "temperature_2m",
             "humidity_pct": "relative_humidity_2m", "wind_speed_kmh": "wind_speed_10m"}
    out = log[["issued_from", "forecast_for"]].copy()
    for name, column in pairs.items():
        out[f"{name}_pred"] = log[name].values
        out[f"{name}_actual"] = out["forecast_for"].map(obs[column])
        out[f"{name}_naive"] = out["issued_from"].map(obs[column])
    return out.dropna(subset=["aqi_actual"]).reset_index(drop=True)