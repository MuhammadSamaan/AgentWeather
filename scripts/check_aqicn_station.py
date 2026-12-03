import os
import requests
from dotenv import load_dotenv

load_dotenv()

token = os.getenv("AQICN_TOKEN")
r = requests.get(
    "https://api.waqi.info/search/",
    params={"token": token, "keyword": "karachi"},
    timeout=30,
).json()

print("status:", r["status"])
if r["status"] != "ok":
    print(r)
else:
    for s in r["data"]:
        print(s["uid"], "|", s["station"]["name"], "| AQI:", s["aqi"], "| time:", s["time"]["stime"])