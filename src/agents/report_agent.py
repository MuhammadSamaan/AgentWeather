import json
import os
import time

import requests
from dotenv import load_dotenv

from src.agents.state import log_entry
from src.store.agent_logs import elapsed_ms, record_llm_call

load_dotenv()

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODELS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]
COMPASS = ["north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west"]

SYSTEM_PROMPT = (
    "You are a weather assistant for Karachi, Pakistan. Write a short, friendly weather and "
    "air-quality report (at most 120 words) in simple English for ordinary people. "
    "Use ONLY the numbers in the provided data and never invent values. "
    "Mention every alert and give one or two practical tips. Do not use headings or emojis. "
    "The forecast is for the same time tomorrow (24 hours ahead). Only aqi_now and "
    "temperature_now_c describe current conditions; describe them as 'now'. Every other "
    "value (humidity, UV, wind, rain, forecast AQI and temperature) is tomorrow's forecast, "
    "so never describe it as current. "
    "Air-quality categories are provided as aqi_now_category and aqi_forecast_category: use "
    "those exact words and never classify an AQI number yourself."
)



def compass(degrees):
    return COMPASS[int((degrees % 360) / 45 + 0.5) % 8]

AQI_BANDS = [(50, "Good"), (100, "Moderate"), (150, "Unhealthy for Sensitive Groups"),
             (200, "Unhealthy"), (300, "Very Unhealthy")]


def aqi_category(value):
    for limit, label in AQI_BANDS:
        if value <= limit:
            return label
    return "Hazardous"


def facts_for_report(fc, alerts):
    f = fc["forecast"]
    return {
        "forecast_time_local": fc["forecast_for_local"],
        "aqi_now": fc["current"]["aqi"],
        "aqi_now_category": aqi_category(fc["current"]["aqi"]),
        "aqi_forecast": round(f["aqi"]),
        "aqi_forecast_category": aqi_category(f["aqi"]),
        "temperature_now_c": fc["current"]["temperature_c"],
        "temperature_forecast_c": round(f["temperature_c"], 1),
        "humidity_pct": round(f["humidity_pct"]),
        "uv_index": round(f["uv_index"], 1),
        "wind_speed_kmh": round(f["wind_speed_kmh"], 1),
        "wind_from": compass(f["wind_direction_deg"]),
        "rain_probability_pct": round(fc["rain_probability"] * 100),
        "rain_mm": f["precipitation_mm"],
        "alerts": [a["message"] for a in alerts],
    }


def template_report(facts):
    text = (f"Forecast for {facts['forecast_time_local']}: AQI around {facts['aqi_forecast']} "
            f"({facts['aqi_forecast_category']}; now {facts['aqi_now']:.0f}, "
            f"{facts['aqi_now_category']}), temperature {facts['temperature_forecast_c']} C, "
            f"humidity {facts['humidity_pct']}%, UV index {facts['uv_index']}, wind "
            f"{facts['wind_speed_kmh']} km/h from the {facts['wind_from']}. "
            f"Chance of rain: {facts['rain_probability_pct']}%.")

    if facts["alerts"]:
        text += " Alerts: " + " ".join(facts["alerts"])
    return text

def llm_report(facts):
    prompt = SYSTEM_PROMPT + "\n\n" + json.dumps(facts)
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        record_llm_call("report", "none", prompt, "failed", 0,
                        error="GROQ_API_KEY is not set", fallback="template")
        raise RuntimeError("GROQ_API_KEY is not set")
    models = [os.environ["GROQ_MODEL"]] if os.environ.get("GROQ_MODEL") else DEFAULT_MODELS
    last_error = None
    for index, model in enumerate(models):
        started = time.perf_counter()
        try:
            response = requests.post(
                GROQ_URL, timeout=60,
                headers={"Authorization": f"Bearer {key}"},
                json={"model": model, "temperature": 0.3, "max_tokens": 1000,
                      "reasoning_effort": "low",
                      "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                                   {"role": "user", "content": json.dumps(facts)}]})
            response.raise_for_status()
            text = (response.json()["choices"][0]["message"].get("content") or "").strip()
            if not text:
                raise ValueError("empty response")
            record_llm_call("report", model, prompt, "ok", elapsed_ms(started), response=text)
            return text, model
        except Exception as exc:
            detail = getattr(getattr(exc, "response", None), "text", "")[:150]
            last_error = RuntimeError(f"{model}: {type(exc).__name__} {detail}".strip())
            fallback = "next_model" if index < len(models) - 1 else "template"
            record_llm_call("report", model, prompt, "failed", elapsed_ms(started),
                            error=str(last_error), fallback=fallback)
    raise last_error


def report_agent(state):
    fc = state.get("forecast")
    if not fc:
        return {"report": None, "report_source": "none",
                "log": [log_entry("report", "No forecast available, no report written", "warning")]}
    facts = facts_for_report(fc, state.get("alerts", []))
    try:
        text, model = llm_report(facts)
        return {"report": text, "report_source": f"groq:{model}",
                "log": [log_entry("report", f"Report written by Groq model {model}")]}
    except Exception as exc:
        return {"report": template_report(facts), "report_source": "template",
                "log": [log_entry("report", f"LLM unavailable ({exc}); used template report",
                                  "warning")]}