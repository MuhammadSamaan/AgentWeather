import time

import pandas as pd
import requests

from src.config import AIR_VARS, LAT, LON, TIMEZONE, WEATHER_VARS

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
AIR_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"


def _chunks(start, end, days=90):
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    while s <= e:
        c_end = min(s + pd.Timedelta(days=days - 1), e)
        yield s.strftime("%Y-%m-%d"), c_end.strftime("%Y-%m-%d")
        s = c_end + pd.Timedelta(days=1)


def _request_hourly(url, params, retries=4, timeout=120):
    for attempt in range(1, retries + 1):
        try:
            response = requests.get(url, params=params, timeout=timeout)
            response.raise_for_status()
            break
        except requests.exceptions.RequestException as exc:
            if attempt == retries:
                raise
            wait = 5 * attempt
            print(f"Request failed ({exc.__class__.__name__}); retry {attempt}/{retries - 1} in {wait}s")
            time.sleep(wait)
    df = pd.DataFrame(response.json()["hourly"])
    df["time"] = pd.to_datetime(df["time"], utc=True)
    return df


def _get_hourly(url, variables, start, end):
    params = {
        "latitude": LAT,
        "longitude": LON,
        "hourly": ",".join(variables),
        "start_date": start,
        "end_date": end,
        "timezone": TIMEZONE,
    }
    return _request_hourly(url, params)


def _fetch_all(url, variables, start, end):
    parts = [_get_hourly(url, variables, s, e) for s, e in _chunks(start, end)]
    return pd.concat(parts, ignore_index=True).drop_duplicates(subset="time")


def fetch_weather(start, end):
    return _fetch_all(ARCHIVE_URL, WEATHER_VARS, start, end)


def fetch_air_quality(start, end):
    return _fetch_all(AIR_URL, AIR_VARS, start, end)


def fetch_range(start, end):
    weather = fetch_weather(start, end)
    air = fetch_air_quality(start, end)
    merged = weather.merge(air, on="time", how="outer")
    return merged.sort_values("time").reset_index(drop=True)


def _get_recent(url, variables, past_days):
    params = {
        "latitude": LAT,
        "longitude": LON,
        "hourly": ",".join(variables),
        "past_days": past_days,
        "forecast_days": 1,
        "timezone": TIMEZONE,
    }
    return _request_hourly(url, params)


def fetch_recent(past_days=7):
    weather = _get_recent(FORECAST_URL, WEATHER_VARS, past_days)
    air = _get_recent(AIR_URL, AIR_VARS, past_days)
    merged = weather.merge(air, on="time", how="outer").sort_values("time")
    now_hour = pd.Timestamp.now(tz="UTC").floor("h")
    merged = merged[merged["time"] <= now_hour]
    return merged.dropna(how="any").reset_index(drop=True)