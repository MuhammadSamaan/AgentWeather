CITY = "Karachi"
LAT, LON = 24.8607, 67.0011
TIMEZONE = "UTC"

# Open-Meteo weather (archive/forecast API) 
WEATHER_VARS = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
    "wind_direction_10m",
]

# Open-Meteo air-quality API 
AIR_VARS = [
    "us_aqi",
    "pm2_5",
    "pm10",
    "ozone",
    "nitrogen_dioxide",
    "sulphur_dioxide",
    "carbon_monoxide",
    "uv_index",
]

# Labels for charts and reports
PRETTY_NAMES = {
    "temperature_2m": "Temperature (°C)",
    "relative_humidity_2m": "Humidity (%)",
    "precipitation": "Rainfall (mm)",
    "wind_speed_10m": "Wind speed (km/h)",
    "wind_direction_10m": "Wind direction (°)",
    "us_aqi": "US AQI",
    "pm2_5": "PM2.5 (µg/m³)",
    "pm10": "PM10 (µg/m³)",
    "ozone": "Ozone (µg/m³)",
    "nitrogen_dioxide": "NO₂ (µg/m³)",
    "sulphur_dioxide": "SO₂ (µg/m³)",
    "carbon_monoxide": "CO (µg/m³)",
    "uv_index": "UV index",
}