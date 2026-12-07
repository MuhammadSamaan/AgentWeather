import time
import requests
import pandas as pd

from src.config import LAT, LON, TIMEZONE, WEATHER_VARS, AIR_VARS

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
AIR_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"


def _chunks(start, end, days=90):
    """Lambi date range ko 90-din ke tukron me todta hai."""
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    while s <= e:
        c_end = min(s + pd.Timedelta(days=days - 1), e)
        yield s.strftime("%Y-%m-%d"), c_end.strftime("%Y-%m-%d")
        s = c_end + pd.Timedelta(days=1)


def _get_hourly(url, variables, start, end, retries=4, timeout=120):
    """Request one chunk of hourly data and return it as a DataFrame (UTC timestamps).

    Retries with an increasing wait because the free API occasionally times out.
    """
    params = {
        "latitude": LAT,
        "longitude": LON,
        "hourly": ",".join(variables),
        "start_date": start,
        "end_date": end,
        "timezone": TIMEZONE,
    }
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


def _fetch_all(url, variables, start, end):
    """Saare tukre jod kar ek table banata hai."""
    parts = [_get_hourly(url, variables, s, e) for s, e in _chunks(start, end)]
    return pd.concat(parts, ignore_index=True).drop_duplicates(subset="time")


def fetch_weather(start, end):
    return _fetch_all(ARCHIVE_URL, WEATHER_VARS, start, end)


def fetch_air_quality(start, end):
    return _fetch_all(AIR_URL, AIR_VARS, start, end)


def fetch_range(start, end):
    """Weather + air quality ko 'time' par jod kar ek record per timestamp."""
    weather = fetch_weather(start, end)
    air = fetch_air_quality(start, end)
    merged = weather.merge(air, on="time", how="outer")
    return merged.sort_values("time").reset_index(drop=True)