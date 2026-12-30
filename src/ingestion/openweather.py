import os

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

from src.config import AIR_VARS, LAT, LON, WEATHER_VARS

WEATHER_URL = "https://api.openweathermap.org/data/2.5/weather"
POLLUTION_URL = "https://api.openweathermap.org/data/2.5/air_pollution"
MS_TO_KMH = 3.6

PM25_BREAKPOINTS = [(0.0, 12.0, 0, 50), (12.1, 35.4, 51, 100), (35.5, 55.4, 101, 150),
                    (55.5, 150.4, 151, 200), (150.5, 250.4, 201, 300),
                    (250.5, 350.4, 301, 400), (350.5, 500.4, 401, 500)]
PM10_BREAKPOINTS = [(0, 54, 0, 50), (55, 154, 51, 100), (155, 254, 101, 150),
                    (255, 354, 151, 200), (355, 424, 201, 300),
                    (425, 504, 301, 400), (505, 604, 401, 500)]


def sub_index(value, breakpoints):
    for low, high, index_low, index_high in breakpoints:
        if value <= high:
            return index_low + (index_high - index_low) * (max(value, low) - low) / (high - low)
    return 500.0


def us_aqi_from_particles(pm2_5, pm10):
    return round(max(sub_index(pm2_5, PM25_BREAKPOINTS), sub_index(pm10, PM10_BREAKPOINTS)))


def _get(url, params):
    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()
    return response.json()


def fetch_fallback():
    load_dotenv()
    params = {"lat": LAT, "lon": LON, "appid": os.environ["OPENWEATHER_API_KEY"]}
    weather = _get(WEATHER_URL, {**params, "units": "metric"})
    air = _get(POLLUTION_URL, params)["list"][0]["components"]
    row = {
        "time": pd.Timestamp.now(tz="UTC").floor("h"),
        "temperature_2m": weather["main"]["temp"],
        "relative_humidity_2m": weather["main"]["humidity"],
        "precipitation": weather.get("rain", {}).get("1h", 0.0),
        "wind_speed_10m": weather["wind"]["speed"] * MS_TO_KMH,
        "wind_direction_10m": weather["wind"].get("deg", np.nan),
        "us_aqi": us_aqi_from_particles(air["pm2_5"], air["pm10"]),
        "pm2_5": air["pm2_5"],
        "pm10": air["pm10"],
        "ozone": air["o3"],
        "nitrogen_dioxide": air["no2"],
        "sulphur_dioxide": air["so2"],
        "carbon_monoxide": air["co"],
        "uv_index": np.nan,
    }
    return pd.DataFrame([row])[["time"] + WEATHER_VARS + AIR_VARS]