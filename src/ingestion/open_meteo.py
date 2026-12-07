"""Fetch and fuse hourly weather and air-quality data from Open-Meteo."""

import time

import pandas as pd
import requests

from src.config import AIR_VARS, LAT, LON, TIMEZONE, WEATHER_VARS

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
AIR_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"


def _chunks(start, end, days=90):
    """Split a long date range into consecutive chunks of at most `days` days."""
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    while s <= e:
        c_end = min(s + pd.Timedelta(days=days - 1), e)
        yield s.strftime("%Y-%m-%d"), c_end.strftime("%Y-%m-%d")
        s = c_end + pd.Timedelta(days=1)


def _request_hourly(url, params, retries=4, timeout=120):
    """GET an hourly Open-Meteo endpoint and return a DataFrame (UTC timestamps).

    Retries with an increasing wait because the free API occasionally times out.
    """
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
    """Request one chunk of hourly data for a date range."""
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
    """Fetch every chunk in the date range and concatenate them into one DataFrame."""
    parts = [_get_hourly(url, variables, s, e) for s, e in _chunks(start, end)]
    return pd.concat(parts, ignore_index=True).drop_duplicates(subset="time")


def fetch_weather(start, end):
    """Return hourly weather observations (ERA5 archive) for the date range."""
    return _fetch_all(ARCHIVE_URL, WEATHER_VARS, start, end)


def fetch_air_quality(start, end):
    """Return hourly air-quality and UV data for the date range."""
    return _fetch_all(AIR_URL, AIR_VARS, start, end)


def fetch_range(start, end):
    """Fuse weather and air-quality data into one record per UTC timestamp.

    An outer join is used so that an hour present in only one source is kept.
    """
    weather = fetch_weather(start, end)
    air = fetch_air_quality(start, end)
    merged = weather.merge(air, on="time", how="outer")
    return merged.sort_values("time").reset_index(drop=True)


def _get_recent(url, variables, past_days):
    """Request the last `past_days` days (plus today) of hourly data."""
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
    """Return the most recent hourly data, ready to append to the raw feature group.

    The archive API lags by about 5 days, so the latest days come from the
    forecast API (weather) and the air-quality API (no lag), both with `past_days`.
    Hours that have not happened yet are dropped: only observed/analysed hours
    up to the current UTC hour are kept.
    """
    weather = _get_recent(FORECAST_URL, WEATHER_VARS, past_days)
    air = _get_recent(AIR_URL, AIR_VARS, past_days)
    merged = weather.merge(air, on="time", how="outer").sort_values("time")
    now_hour = pd.Timestamp.now(tz="UTC").floor("h")
    merged = merged[merged["time"] <= now_hour]
    return merged.dropna(how="any").reset_index(drop=True)