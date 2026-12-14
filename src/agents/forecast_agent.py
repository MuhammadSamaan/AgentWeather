"""Forecast agent: produce the 24 h ahead forecast for all metrics."""
from src.agents.forecast_tool import get_latest_forecast
from src.agents.state import log_entry


def forecast_agent(state):
    try:
        fc = get_latest_forecast()
    except Exception as exc:  # never crash the whole graph
        return {"forecast": None,
                "log": [log_entry("forecast", f"Forecast failed: {type(exc).__name__}: {exc}", "error")]}
    f = fc["forecast"]
    message = (f"Forecast for {fc['forecast_for_local']}: AQI {f['aqi']:.0f}, "
               f"{f['temperature_c']:.1f} C, rain probability {fc['rain_probability']:.0%}")
    return {"forecast": fc, "log": [log_entry("forecast", message)]}