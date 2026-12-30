import math 
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

from src.config import LAT, LON
from src.ingestion.openweather import fetch_fallback

BOUNDS_URL = "https://api.waqi.info/map/bounds/"
BOX_DEGREES = 0.5
MAX_DISTANCE_KM = 50
COMPARED = ["temperature_2m", "relative_humidity_2m", "wind_speed_10m", "us_aqi", "pm2_5"]
LOG_PATH = Path("reports/source_check.csv")


def distance_km(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = (math.sin((p2 - p1) / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return 6371 * 2 * math.asin(math.sqrt(a))


def aqicn_reading():
    empty = {"aqicn_station": "", "aqicn_distance_km": float("nan"), "aqicn_aqi": float("nan")}
    load_dotenv()
    token = os.getenv("AQICN_TOKEN")
    if not token:
        return {**empty, "aqicn_note": "token missing"}
    box = f"{LAT - BOX_DEGREES},{LON - BOX_DEGREES},{LAT + BOX_DEGREES},{LON + BOX_DEGREES}"
    reply = requests.get(BOUNDS_URL, params={"latlng": box, "token": token}, timeout=30).json()
    if reply.get("status") != "ok":
        return {**empty, "aqicn_note": "request failed"}
    best = None
    for station in reply["data"]:
        try:
            aqi = float(station["aqi"])
        except (TypeError, ValueError):
            continue
        distance = distance_km(LAT, LON, station["lat"], station["lon"])
        if distance <= MAX_DISTANCE_KM and (best is None or distance < best["aqicn_distance_km"]):
            best = {"aqicn_station": station["station"]["name"],
                    "aqicn_distance_km": round(distance, 1), "aqicn_aqi": aqi}
    if best is None:
        return {**empty, "aqicn_note": f"no live station within {MAX_DISTANCE_KM} km"}
    return {**best, "aqicn_note": "ok"}


def source_check(reference):
    other = fetch_fallback().iloc[0]
    result = {}
    for column in COMPARED:
        result[f"{column}_open_meteo"] = round(float(reference[column]), 1)
        result[f"{column}_openweather"] = round(float(other[column]), 1)
    result.update(aqicn_reading())
    return result


def describe(result):
    parts = []
    for column, label in [("temperature_2m", "temperature"), ("relative_humidity_2m", "humidity"),
                          ("us_aqi", "AQI")]:
        a, b = result[f"{column}_open_meteo"], result[f"{column}_openweather"]
        parts.append(f"{label} {a:g} vs {b:g}")
    if result["aqicn_note"] == "ok":
        parts.append(f"AQICN {result['aqicn_aqi']:g} ({result['aqicn_station']}, "
                     f"{result['aqicn_distance_km']:g} km)")
    else:
        parts.append(f"AQICN: {result['aqicn_note']}")
    return "Source check (Open-Meteo vs OpenWeather): " + " | ".join(parts)


def log_source_check(reference):
    try:
        print(describe(source_check(reference)))
    except Exception as exc:
        print(f"Source check skipped ({exc.__class__.__name__})")


def append_log(result):
    row = pd.DataFrame([{"checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                         **result}])
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    row.to_csv(LOG_PATH, mode="a", header=not LOG_PATH.exists(), index=False)