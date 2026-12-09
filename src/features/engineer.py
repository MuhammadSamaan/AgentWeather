"""Imputation, feature engineering and target creation for AgentWeather.

Leakage rule: every feature at hour t uses only information available at or
before hour t. Targets are the observed values 24 hours later (t + 24h).
"""

import numpy as np
import pandas as pd

HORIZON_HOURS = 24
RAIN_THRESHOLD_MM = 0.1

# Columns that change smoothly -> time interpolation for short gaps
SMOOTH_COLS = ["temperature_2m", "relative_humidity_2m"]
# Spiky or circular columns -> forward fill for short gaps (no interpolation)
SPIKY_COLS = [
    "wind_speed_10m", "wind_direction_10m", "us_aqi", "pm2_5", "pm10",
    "ozone", "nitrogen_dioxide", "sulphur_dioxide", "carbon_monoxide", "uv_index",
]
RAIN_COL = "precipitation"
VALUE_COLS = SMOOTH_COLS + SPIKY_COLS + [RAIN_COL]

MAX_SMOOTH_GAP = 6   # hours
MAX_SHORT_GAP = 3    # hours

# The forecast metrics (wind has two targets, rain has mm + probability)
MODEL_METRICS = [
    "us_aqi", "temperature_2m", "precipitation", "relative_humidity_2m",
    "uv_index", "wind_speed_10m", "wind_direction_10m",
]
FEATURE_BASE = [
    "us_aqi", "temperature_2m", "precipitation", "relative_humidity_2m",
    "uv_index", "wind_speed_10m", "wind_u", "wind_v",
]
LAG_HOURS = (1, 3, 24, 48, 72, 168)
ROLL_WINDOWS = (6, 24)


def impute(df):
    """Fill missing values and return (clean_df, report).

    Strategy (documented for the report):
      1. Re-index to a complete hourly UTC index so hidden gaps become visible.
      2. Smooth metrics (temperature, humidity): time interpolation, max 6 h.
      3. Spiky/circular metrics (wind, AQI, pollutants, UV): forward fill, max 3 h.
      4. Anything still missing: value from the same hour yesterday (past data only).
      5. Precipitation: still-missing hours are assumed dry (0 mm).
    """
    df = df.sort_values("time").copy()
    city = df["city"].iloc[0]
    df = df.set_index("time")
    full_index = pd.date_range(df.index.min(), df.index.max(), freq="h")
    df = df.reindex(full_index)
    df.index.name = "time"
    df["city"] = city

    before = df[VALUE_COLS].isna().sum()

    df[SMOOTH_COLS] = df[SMOOTH_COLS].interpolate(
        method="time", limit=MAX_SMOOTH_GAP, limit_area="inside")
    for col in SPIKY_COLS:
        df[col] = df[col].ffill(limit=MAX_SHORT_GAP)
    for col in SMOOTH_COLS + SPIKY_COLS:
        df[col] = df[col].fillna(df[col].shift(24))
    df[RAIN_COL] = df[RAIN_COL].fillna(0.0)

    after = df[VALUE_COLS].isna().sum()
    report = pd.DataFrame({"missing_before": before, "missing_after": after})
    return df.reset_index(), report


def add_features(df):
    """Add calendar, wind-vector, lag, rolling and rate-of-change features."""
    df = df.sort_values("time").reset_index(drop=True)
    t = df["time"]

    new = {
        "hour": t.dt.hour,
        "day_of_week": t.dt.dayofweek,
        "month": t.dt.month,
        "hour_sin": np.sin(2 * np.pi * t.dt.hour / 24),
        "hour_cos": np.cos(2 * np.pi * t.dt.hour / 24),
        "month_sin": np.sin(2 * np.pi * t.dt.month / 12),
        "month_cos": np.cos(2 * np.pi * t.dt.month / 12),
    }
    rad = np.deg2rad(df["wind_direction_10m"])
    new["wind_u"] = -df["wind_speed_10m"] * np.sin(rad)
    new["wind_v"] = -df["wind_speed_10m"] * np.cos(rad)
    df = pd.concat([df, pd.DataFrame(new)], axis=1)

    derived = {}
    for col in FEATURE_BASE:
        for lag in LAG_HOURS:
            derived[f"{col}_lag{lag}h"] = df[col].shift(lag)
        for w in ROLL_WINDOWS:
            roll = df[col].rolling(w)
            derived[f"{col}_roll{w}h_mean"] = roll.mean()
            derived[f"{col}_roll{w}h_std"] = roll.std()
        derived[f"{col}_diff1h"] = df[col].diff(1)
        derived[f"{col}_samehour3d_mean"] = (df[col] + df[col].shift(24) + df[col].shift(48)) / 3
    return pd.concat([df, pd.DataFrame(derived)], axis=1)


def add_targets(df):
    """Add target_* columns: the observed value 24 h ahead (last 24 rows stay NaN)."""
    df = df.sort_values("time").reset_index(drop=True)
    targets = {f"target_{c}": df[c].shift(-HORIZON_HOURS) for c in MODEL_METRICS}
    df = pd.concat([df, pd.DataFrame(targets)], axis=1)
    rain = (df["target_precipitation"] >= RAIN_THRESHOLD_MM).astype("float64")
    df["target_rain"] = rain.where(df["target_precipitation"].notna())
    return df


def build_dataset(raw_df):
    """Run the full pipeline: impute -> features -> targets. Returns (dataset, report)."""
    clean, report = impute(raw_df)
    dataset = add_targets(add_features(clean))
    return dataset, report