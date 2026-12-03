import os
import requests
from dotenv import load_dotenv

load_dotenv()  

LAT, LON = 24.8607, 67.0011  

def test_open_meteo():
    r = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={"latitude": LAT, "longitude": LON,
                "hourly": "temperature_2m", "forecast_days": 1},
        timeout=30)
    r.raise_for_status()
    print("Open-Meteo OK:", r.json()["hourly"]["temperature_2m"][:3])


def test_aqicn():
    token = os.getenv("AQICN_TOKEN")
    if not token:
        print("AQICN SKIPPED: Token is Empty!")
        return
    r = requests.get(f"https://api.waqi.info/feed/geo:{LAT};{LON}/",
                     params={"token": token}, timeout=30).json()
    if r["status"] == "ok":
        print("AQICN OK:", r["data"]["city"]["name"], "AQI =", r["data"]["aqi"])
    else:
        print("AQICN FAIL:", r)


def test_openweather():
    key = os.getenv("OPENWEATHER_API_KEY")
    if not key:
        print("OpenWeather SKIPPED: Key is Empty!")
        return
    r = requests.get("https://api.openweathermap.org/data/2.5/weather",
                     params={"lat": LAT, "lon": LON, "units": "metric", "appid": key},
                     timeout=30)
    print("OpenWeather:", r.status_code, r.json().get("main"))


def test_groq():
    key = os.getenv("GROQ_API_KEY")
    if not key:
        print("Groq SKIPPED: Key is Empty!")
        return
    r = requests.get("https://api.groq.com/openai/v1/models",
                     headers={"Authorization": f"Bearer {key}"}, timeout=30)
    print("Groq:", r.status_code)


def test_hopsworks():
    key = os.getenv("HOPSWORKS_API_KEY")
    project_name = os.getenv("HOPSWORKS_PROJECT")
    host = os.getenv("HOPSWORKS_HOST")
    if not (key and project_name and host):
        print("Hopsworks SKIPPED: In .env API_KEY, PROJECT or HOST is Empty!")
        return
    import hopsworks
    project = hopsworks.login(
        project=project_name,
        host=host,
        port=443,
        api_key_value=key,
    )
    project.get_feature_store()
    print("Hopsworks OK, project:", project.name)


if __name__ == "__main__":
    for t in (test_open_meteo, test_aqicn, test_openweather, test_groq, test_hopsworks):
        try:
            t()
        except Exception as e:
            print(f"{t.__name__} FAILED -> {e}")