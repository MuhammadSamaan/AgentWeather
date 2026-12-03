import requests
import pandas as pd

LAT, LON = 24.8607, 67.0011 

def fetch(url, hourly, start, end):
    r = requests.get(url, params={
        "latitude": LAT, "longitude": LON,
        "hourly": ",".join(hourly),
        "start_date": start, "end_date": end,
        "timezone": "UTC",
    }, timeout=60)
    print(url.split("//")[1].split("/")[0], start, "->", r.status_code)
    r.raise_for_status()
    return pd.DataFrame(r.json()["hourly"])


# 1) Weather history
weather = fetch(
    "https://archive-api.open-meteo.com/v1/archive",
    ["temperature_2m", "relative_humidity_2m", "precipitation",
     "wind_speed_10m", "wind_direction_10m"],
    "2025-01-01", "2025-01-03")
print(weather.head(3))
print("weather rows:", len(weather), "\n")

# 2) AQI + UV history 
for start in ("2025-01-01", "2023-01-01", "2022-09-01"):
    try:
        air = fetch(
            "https://air-quality-api.open-meteo.com/v1/air-quality",
            ["us_aqi", "pm2_5", "pm10", "uv_index"], start, start)
        print(air.head(3))
        print("rows:", len(air), "| non-null:", air.notna().sum().to_dict(), "\n")
    except Exception as e:
        print("FAILED for", start, "->", e, "\n")