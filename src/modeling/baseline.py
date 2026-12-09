"""Naive baseline: forecast for t + 24 h = the value observed at t (same hour yesterday)."""

import numpy as np
import pandas as pd

# target column -> the current-value column the naive forecast copies
NAIVE_SOURCE = {
    "target_us_aqi": "us_aqi",
    "target_temperature_2m": "temperature_2m",
    "target_precipitation": "precipitation",
    "target_relative_humidity_2m": "relative_humidity_2m",
    "target_uv_index": "uv_index",
    "target_wind_speed_10m": "wind_speed_10m",
    "target_wind_direction_10m": "wind_direction_10m",
}
RAIN_THRESHOLD_MM = 0.1


def circular_diff(pred, actual):
    """Smallest signed angle between two directions in degrees (-180..180)."""
    return (pred - actual + 180) % 360 - 180


def regression_report(df):
    """RMSE, MAE and R2 of the naive forecast for every regression target."""
    rows = []
    for target, source in NAIVE_SOURCE.items():
        actual, pred = df[target], df[source]
        if target == "target_wind_direction_10m":
            err = circular_diff(pred, actual)
            r2 = np.nan  # R2 is not meaningful for an angle
        else:
            err = pred - actual
            r2 = 1 - (err ** 2).sum() / ((actual - actual.mean()) ** 2).sum()
        rows.append({
            "target": target.replace("target_", ""),
            "RMSE": np.sqrt((err ** 2).mean()),
            "MAE": err.abs().mean(),
            "R2": r2,
        })
    return pd.DataFrame(rows).set_index("target").round(3)


def rain_report(df):
    """Precision / recall of the naive rain forecast ('raining now' => 'rain tomorrow')."""
    pred = (df["precipitation"] >= RAIN_THRESHOLD_MM).astype(int)
    actual = df["target_rain"].astype(int)
    tp = int(((pred == 1) & (actual == 1)).sum())
    fp = int(((pred == 1) & (actual == 0)).sum())
    fn = int(((pred == 0) & (actual == 1)).sum())
    return {
        "rain_hours": int(actual.sum()),
        "precision": round(tp / (tp + fp), 3) if tp + fp else float("nan"),
        "recall": round(tp / (tp + fn), 3) if tp + fn else float("nan"),
    }