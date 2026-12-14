"""Alert agent: turn the forecast into plain-language warnings using simple thresholds."""
from src.agents.state import log_entry

AQI_BANDS = [(301, "critical", "Hazardous"), (201, "critical", "Very Unhealthy"),
             (151, "warning", "Unhealthy"), (101, "warning", "Unhealthy for Sensitive Groups")]


def build_alerts(fc):
    """Return a list of {type, severity, message} dictionaries for the forecast."""
    f = fc["forecast"]
    alerts = []

    for limit, severity, label in AQI_BANDS:
        if f["aqi"] >= limit:
            alerts.append({"type": "air_quality", "severity": severity,
                           "message": f"Air quality expected to be {label} (AQI {f['aqi']:.0f})."})
            break
    if f["temperature_c"] >= 40:
        alerts.append({"type": "heat", "severity": "critical",
                       "message": f"Extreme heat expected ({f['temperature_c']:.1f} C)."})
    elif f["temperature_c"] >= 36:
        alerts.append({"type": "heat", "severity": "warning",
                       "message": f"Hot weather expected ({f['temperature_c']:.1f} C)."})
    elif f["temperature_c"] <= 10:
        alerts.append({"type": "cold", "severity": "warning",
                       "message": f"Unusually cold weather expected ({f['temperature_c']:.1f} C)."})
    if f["uv_index"] >= 11:
        alerts.append({"type": "uv", "severity": "critical",
                       "message": f"Extreme UV index expected ({f['uv_index']:.1f})."})
    elif f["uv_index"] >= 8:
        alerts.append({"type": "uv", "severity": "warning",
                       "message": f"Very high UV index expected ({f['uv_index']:.1f})."})
    if f["wind_speed_kmh"] >= 50:
        alerts.append({"type": "wind", "severity": "critical",
                       "message": f"Very strong wind expected ({f['wind_speed_kmh']:.0f} km/h)."})
    elif f["wind_speed_kmh"] >= 35:
        alerts.append({"type": "wind", "severity": "warning",
                       "message": f"Strong wind expected ({f['wind_speed_kmh']:.0f} km/h)."})
    if fc["rain_probability"] >= 0.5:
        alerts.append({"type": "rain", "severity": "warning",
                       "message": f"Rain is likely ({fc['rain_probability']:.0%} chance)."})
    elif fc["rain_expected"]:
        alerts.append({"type": "rain", "severity": "info",
                       "message": f"Rain is possible ({fc['rain_probability']:.0%} chance)."})
    return alerts


def alert_agent(state):
    fc = state.get("forecast")
    if not fc:
        return {"alerts": [], "log": [log_entry("alert", "No forecast available, skipping alerts", "warning")]}
    alerts = build_alerts(fc)
    summary = f"{len(alerts)} alert(s) raised" if alerts else "No alerts: conditions are normal"
    return {"alerts": alerts, "log": [log_entry("alert", summary)]}