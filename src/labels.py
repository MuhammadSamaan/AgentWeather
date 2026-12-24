"""Readable names for model features, targets and models (used in charts and the dashboard)."""

import re

BASE_NAMES = {
    "temperature_2m": "temperature",
    "relative_humidity_2m": "humidity",
    "precipitation": "rainfall",
    "wind_speed_10m": "wind speed",
    "wind_direction_10m": "wind direction",
    "us_aqi": "AQI",
    "pm2_5": "PM2.5",
    "pm10": "PM10",
    "ozone": "ozone",
    "nitrogen_dioxide": "NO2",
    "sulphur_dioxide": "SO2",
    "carbon_monoxide": "CO",
    "uv_index": "UV index",
    "wind_u": "east-west wind",
    "wind_v": "north-south wind",
}
CALENDAR = {
    "month_sin": "month of year (sin)",
    "month_cos": "month of year (cos)",
    "hour_sin": "hour of day (sin)",
    "hour_cos": "hour of day (cos)",
    "dow_sin": "day of week (sin)",
    "dow_cos": "day of week (cos)",
}
TARGET_NAMES = {
    "target_us_aqi": "AQI",
    "target_temperature_2m": "Temperature",
    "target_precipitation": "Rainfall",
    "target_relative_humidity_2m": "Humidity",
    "target_uv_index": "UV index",
    "target_wind_speed_10m": "Wind speed",
    "target_wind_direction_10m": "Wind direction",
}
MODEL_NAMES = {
    "hgb": "Gradient boosting",
    "ridge": "Ridge regression",
    "hgb_res": "Gradient boosting (residual)",
    "ridge_res": "Ridge (residual)",
}
METRIC_COLUMNS = {
    "target": "Forecast of",
    "model": "Model",
    "rmse": "RMSE",
    "naive_rmse": "Naive RMSE",
    "rmse_gain_pct": "Better than naive (%)",
    "mae": "MAE",
    "r2": "R²",
}

_PATTERN = re.compile(
    r"^(?P<base>.+?)_(?:(?P<lag>lag(?P<lagh>\d+)h)|(?P<diff>diff(?P<diffh>\d+)h)|"
    r"(?P<roll>roll(?P<rollh>\d+)h_(?P<stat>mean|std))|(?P<same>samehour(?P<sameh>\d+)d_mean))$"
)


def pretty_feature(name):
    """Turn a model feature name such as 'us_aqi_lag24h' into 'AQI, 24 h ago'."""
    if name in CALENDAR:
        return CALENDAR[name]
    m = _PATTERN.match(name)
    if not m:
        return BASE_NAMES.get(name, name.replace("_", " "))
    base = BASE_NAMES.get(m["base"], m["base"].replace("_", " "))
    if m["lag"]:
        return f"{base}, {m['lagh']} h ago"
    if m["diff"]:
        return f"{base}, change in last {m['diffh']} h"
    if m["roll"]:
        word = "average" if m["stat"] == "mean" else "variation"
        return f"{base}, {m['rollh']} h {word}"
    return f"{base}, same hour avg. of last {m['sameh']} days"