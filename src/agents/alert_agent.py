from src.agents.state import log_entry

AUDIENCES = {
    "general_public": "General public",
    "sensitive_groups": "Sensitive groups",
    "outdoor_workers": "Outdoor workers",
}
SEVERITY_RANK = {"info": 1, "warning": 2, "critical": 3}
AQI_BANDS = [(301, "Hazardous"), (201, "Very Unhealthy"), (151, "Unhealthy"),
             (101, "Unhealthy for Sensitive Groups")]

RULES = [
    {"type": "air_quality", "value": lambda fc: fc["forecast"]["aqi"], "below": False,
     "levels": {
         "general_public": [(151, "warning"), (201, "critical")],
         "sensitive_groups": [(101, "warning"), (151, "critical")],
         "outdoor_workers": [(101, "info"), (151, "warning"), (201, "critical")]}},
    {"type": "heat", "value": lambda fc: fc["forecast"]["temperature_c"], "below": False,
     "levels": {
         "general_public": [(36, "warning"), (40, "critical")],
         "sensitive_groups": [(33, "warning"), (38, "critical")],
         "outdoor_workers": [(34, "warning"), (38, "critical")]}},
    {"type": "cold", "value": lambda fc: fc["forecast"]["temperature_c"], "below": True,
     "levels": {
         "general_public": [(10, "warning")],
         "sensitive_groups": [(12, "warning"), (8, "critical")],
         "outdoor_workers": [(10, "info")]}},
    {"type": "humid_heat", "value": lambda fc: fc["forecast"]["humidity_pct"], "below": False,
     "when": lambda fc: fc["forecast"]["temperature_c"] >= 28,
     "levels": {
         "general_public": [(85, "info")],
         "sensitive_groups": [(85, "warning")],
         "outdoor_workers": [(80, "warning"), (90, "critical")]}},
    {"type": "dry_air", "value": lambda fc: fc["forecast"]["humidity_pct"], "below": True,
     "levels": {"sensitive_groups": [(25, "info")]}},
    {"type": "uv", "value": lambda fc: fc["forecast"]["uv_index"], "below": False,
     "levels": {
         "general_public": [(8, "warning"), (11, "critical")],
         "sensitive_groups": [(6, "warning"), (9, "critical")],
         "outdoor_workers": [(6, "warning"), (8, "critical")]}},
    {"type": "wind", "value": lambda fc: fc["forecast"]["wind_speed_kmh"], "below": False,
     "levels": {
         "general_public": [(35, "warning"), (50, "critical")],
         "sensitive_groups": [(30, "warning"), (50, "critical")],
         "outdoor_workers": [(25, "warning"), (40, "critical")]}},
    {"type": "rain", "value": lambda fc: fc["rain_probability"], "below": False,
     "levels": {
         "general_public": [(0.15, "info"), (0.5, "warning"), (0.8, "critical")],
         "sensitive_groups": [(0.3, "info"), (0.5, "warning")],
         "outdoor_workers": [(0.15, "info"), (0.3, "warning"), (0.7, "critical")]}},
]

HEADLINES = {
    "air_quality": {
        "info": "Air quality expected to be {label} (AQI {v:.0f}).",
        "warning": "Air quality expected to be {label} (AQI {v:.0f}).",
        "critical": "Air quality expected to be {label} (AQI {v:.0f})."},
    "heat": {
        "info": "Warm weather expected ({v:.1f} C).",
        "warning": "Hot weather expected ({v:.1f} C).",
        "critical": "Dangerous heat expected ({v:.1f} C)."},
    "cold": {
        "info": "Cool weather expected ({v:.1f} C).",
        "warning": "Unusually cold weather expected ({v:.1f} C).",
        "critical": "Very cold weather expected ({v:.1f} C)."},
    "humid_heat": {
        "info": "Warm and humid conditions expected ({v:.0f}% humidity).",
        "warning": "Very humid heat expected ({v:.0f}% humidity).",
        "critical": "Oppressive humid heat expected ({v:.0f}% humidity)."},
    "dry_air": {
        "info": "Very dry air expected ({v:.0f}% humidity).",
        "warning": "Very dry air expected ({v:.0f}% humidity).",
        "critical": "Very dry air expected ({v:.0f}% humidity)."},
    "uv": {
        "info": "High UV index expected ({v:.1f}).",
        "warning": "Very high UV index expected ({v:.1f}).",
        "critical": "Extreme UV index expected ({v:.1f})."},
    "wind": {
        "info": "Breezy conditions expected ({v:.0f} km/h).",
        "warning": "Strong wind expected ({v:.0f} km/h).",
        "critical": "Very strong wind expected ({v:.0f} km/h)."},
    "rain": {
        "info": "Rain is possible ({v:.0%} chance).",
        "warning": "Rain is likely ({v:.0%} chance).",
        "critical": "Rain is very likely ({v:.0%} chance)."},
}

ADVICE = {
    "air_quality": {
        "general_public": "Limit long outdoor exercise and keep windows closed during peak hours.",
        "sensitive_groups": "Stay indoors where possible, keep medicines at hand and wear a mask outside.",
        "outdoor_workers": "Wear an N95 mask, take regular breaks indoors and avoid heavy exertion."},
    "heat": {
        "general_public": "Avoid the midday sun, drink water often and wear light clothes.",
        "sensitive_groups": "Stay in a cool room, drink water regularly and check on elderly relatives and children.",
        "outdoor_workers": "Rest in the shade every hour, drink water often and move heavy work to early morning or evening."},
    "cold": {
        "general_public": "Dress in warm layers when going out.",
        "sensitive_groups": "Keep elderly people and young children warm indoors.",
        "outdoor_workers": "Wear warm clothing and protect your hands and head."},
    "humid_heat": {
        "general_public": "Expect sticky weather, drink water and rest in ventilated places.",
        "sensitive_groups": "Humid heat is hard on the body, stay in a cool and ventilated room.",
        "outdoor_workers": "Humid heat raises heat stress, take extra breaks and drink water often."},
    "dry_air": {
        "sensitive_groups": "Dry air can irritate the throat and skin, drink water and keep indoor air moist."},
    "uv": {
        "general_public": "Use sunscreen and sunglasses and avoid direct sun around noon.",
        "sensitive_groups": "Keep children and people with sensitive skin out of direct sun and cover up.",
        "outdoor_workers": "Wear a hat, long sleeves and sunscreen, and plan shade breaks."},
    "wind": {
        "general_public": "Secure loose objects and take care when driving or riding a bike.",
        "sensitive_groups": "Stay indoors if you have breathing problems, wind can carry dust.",
        "outdoor_workers": "Stop work at heights and secure loose materials."},
    "rain": {
        "general_public": "Carry an umbrella and allow extra travel time.",
        "sensitive_groups": "Avoid wet, slippery roads and keep warm and dry.",
        "outdoor_workers": "Protect electrical equipment and postpone work on slippery surfaces."},
}


def severity_for(value, levels, below):
    reached = None
    for limit, severity in levels:
        if (value <= limit) if below else (value >= limit):
            reached = severity
    return reached


def aqi_label(aqi):
    return next((label for limit, label in AQI_BANDS if aqi >= limit), "Moderate")


def build_alerts(fc):
    alerts = []
    for rule in RULES:
        if "when" in rule and not rule["when"](fc):
            continue
        value = rule["value"](fc)
        audiences = {}
        for audience, levels in rule["levels"].items():
            severity = severity_for(value, levels, rule["below"])
            if severity:
                audiences[audience] = {"severity": severity,
                                       "advice": ADVICE[rule["type"]][audience]}
        if not audiences:
            continue
        top = max((a["severity"] for a in audiences.values()), key=SEVERITY_RANK.get)
        wording = audiences.get("general_public", {}).get("severity", top)
        label = aqi_label(value) if rule["type"] == "air_quality" else ""
        alerts.append({"type": rule["type"], "severity": top,
                       "message": HEADLINES[rule["type"]][wording].format(v=value, label=label),
                       "audiences": audiences})
    return sorted(alerts, key=lambda a: -SEVERITY_RANK[a["severity"]])


def alert_agent(state):
    fc = state.get("forecast")
    if not fc:
        return {"alerts": [], "log": [log_entry("alert", "No forecast available, skipping alerts", "warning")]}
    alerts = build_alerts(fc)
    summary = f"{len(alerts)} alert(s) raised" if alerts else "No alerts: conditions are normal"
    return {"alerts": alerts, "log": [log_entry("alert", summary)]}