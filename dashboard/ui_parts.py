import html
import math
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from src.config import PRETTY_NAMES

LABEL = "#9CA3AF"
AQI_BANDS = [(0, 50, "#2ECC71"), (50, 100, "#D4AC0D"), (100, 150, "#E67E22"),
             (150, 200, "#E74C3C"), (200, 300, "#8E44AD")]
COMPASS_NAMES = ["north", "north-east", "east", "south-east",
                 "south", "south-west", "west", "north-west"]

CSS = (
    ".block-container{padding-top:2rem;max-width:1200px}"
    ".aw-hero{background:linear-gradient(135deg,#0F172A 0%,#1E3A8A 100%);color:#fff;"
    "border-radius:18px;padding:26px 30px;display:flex;flex-wrap:wrap;gap:16px;"
    "align-items:center;justify-content:space-between;margin-bottom:18px}"
    ".aw-eyebrow{font-size:.85rem;letter-spacing:.08em;text-transform:uppercase;opacity:.75}"
    ".aw-title{font-size:1.9rem;font-weight:700;line-height:1.2;margin:.25rem 0 .4rem}"
    ".aw-meta{font-size:.9rem;opacity:.8}"
    ".aw-pill{border-radius:999px;padding:10px 20px;font-weight:700;font-size:1.05rem;"
    "color:#fff;white-space:nowrap}"
    ".aw-card{background:rgba(128,128,128,.10);border:1px solid rgba(128,128,128,.25);"
    "border-radius:16px;padding:18px 20px;height:100%;box-sizing:border-box}"
    ".aw-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:14px}"
    ".aw-label{font-size:.85rem;opacity:.7;margin-bottom:.3rem}"
    ".aw-value{font-size:1.9rem;font-weight:700;line-height:1.15}"
    ".aw-sub{font-size:.85rem;opacity:.7;margin-top:.3rem}"
    ".aw-h{font-size:1.25rem;font-weight:700;margin:1.6rem 0 .7rem}"
    ".aw-advice{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:14px}"
    ".aw-advice .aw-card{padding:16px 18px}"
    ".aw-adv-title{font-weight:700;margin-bottom:.3rem}"
    ".aw-adv-text{font-size:.92rem;opacity:.85;line-height:1.45}"
    ".aw-report{font-size:1.02rem;line-height:1.65}"
    ".aw-gauge{display:block;margin:0 auto;width:100%;max-width:300px;height:auto}"
    ".aw-center{text-align:center}"
    ".aw-badge{display:inline-block;border-radius:999px;padding:3px 14px;color:#fff;"
    "font-weight:600;font-size:.9rem}"
    "@media (max-width:640px){.aw-hero{padding:20px}.aw-title{font-size:1.45rem}"
    ".aw-value{font-size:1.6rem}}"
)


def signed(value, digits):
    value = round(value, digits) + 0.0
    return f"{value:+.{digits}f}"


def aqi_label(value):
    for limit, label in [(50, "Good"), (100, "Moderate"), (150, "Unhealthy for sensitive groups"),
                         (200, "Unhealthy"), (300, "Very unhealthy")]:
        if value <= limit:
            return label
    return "Hazardous"


def aqi_color(value):
    for limit, color in [(50, "#2ECC71"), (100, "#D4AC0D"), (150, "#E67E22"),
                         (200, "#E74C3C"), (300, "#8E44AD")]:
        if value <= limit:
            return color
    return "#7E0023"


def uv_label(value):
    for limit, label in [(2.9, "Low"), (5.9, "Moderate"), (7.9, "High"), (10.9, "Very high")]:
        if value <= limit:
            return label
    return "Extreme"


def humidity_label(value):
    return "Dry" if value < 30 else "Comfortable" if value < 60 else "Humid"


def compass_name(deg):
    return COMPASS_NAMES[int((deg + 22.5) // 45) % 8]


def _point(cx, cy, radius, value):
    angle = math.pi * (1 - min(max(value, 0), 300) / 300)
    return cx + radius * math.cos(angle), cy - radius * math.sin(angle)


def gauge_svg(value):
    cx, cy, radius = 120, 118, 92
    arcs = ""
    for low, high, color in AQI_BANDS:
        x1, y1 = _point(cx, cy, radius, low)
        x2, y2 = _point(cx, cy, radius, high)
        arcs += (f'<path d="M {x1:.1f} {y1:.1f} A {radius} {radius} 0 0 1 {x2:.1f} {y2:.1f}" '
                 f'fill="none" stroke="{color}" stroke-width="16"/>')
    nx, ny = _point(cx, cy, radius - 22, value)
    return (
        '<svg class="aw-gauge" viewBox="0 0 240 172" xmlns="http://www.w3.org/2000/svg" '
        'role="img" aria-label="AQI gauge">'
        f'{arcs}'
        f'<line x1="{cx}" y1="{cy}" x2="{nx:.1f}" y2="{ny:.1f}" stroke="currentColor" '
        'stroke-width="3.5" stroke-linecap="round"/>'
        f'<circle cx="{cx}" cy="{cy}" r="7" fill="currentColor"/>'
        f'<text x="{cx - radius}" y="{cy + 20}" text-anchor="middle" font-size="11" '
        'fill="currentColor" opacity="0.6">0</text>'
        f'<text x="{cx + radius}" y="{cy + 20}" text-anchor="middle" font-size="11" '
        'fill="currentColor" opacity="0.6">300+</text>'
        f'<text x="{cx}" y="{cy + 50}" text-anchor="middle" font-size="34" font-weight="700" '
        f'fill="currentColor">{value:.0f}</text></svg>')


def advice_cards(f, rain_probability):
    aqi, uv, temp = f["aqi"], f["uv_index"], f["temperature_c"]
    if aqi <= 50:
        air = "Air is clean. A good day for outdoor exercise."
    elif aqi <= 100:
        air = "Air is acceptable. Unusually sensitive people may want shorter outdoor efforts."
    elif aqi <= 150:
        air = ("Children, older adults and people with asthma or heart or lung problems "
               "should reduce long outdoor exertion.")
    elif aqi <= 200:
        air = "Everyone should limit long outdoor activity. A mask helps in traffic areas."
    else:
        air = "Avoid outdoor exercise and keep windows closed if you can."
    if uv < 3:
        sun = "Low UV. No special protection needed."
    elif uv < 6:
        sun = "Moderate UV. Sunscreen and sunglasses are sensible around midday."
    elif uv < 8:
        sun = "High UV. Use sunscreen, a hat, and prefer shade around midday."
    else:
        sun = "Very strong UV. Avoid direct sun at midday and cover up."
    if rain_probability >= 0.5:
        rain = "Rain is likely. Take an umbrella and allow extra travel time."
    elif rain_probability >= 0.2:
        rain = "A small chance of rain. An umbrella in the bag will not hurt."
    else:
        rain = "No rain expected."
    if temp < 15:
        feel = "It will feel cold. Wear warm layers."
    elif temp < 25:
        feel = "Mild weather. A light jacket is enough for the evening."
    elif temp < 33:
        feel = "Warm and comfortable. Drink enough water during the day."
    else:
        feel = "Hot. Stay hydrated and avoid long exposure to the afternoon heat."
    return [("Air quality", air), ("Sun", sun), ("Rain", rain), ("Comfort", feel)]


def outlook_chart(history, target, value, color, title):
    past = history.rename("value").reset_index()
    past.columns = ["time", "value"]
    last_time, last_value = history.index[-1], float(history.iloc[-1])
    link = pd.DataFrame({"time": [last_time, target], "value": [last_value, value]})
    point = pd.DataFrame({"time": [target], "value": [value], "text": [f"{value:.0f}"
                          if title == "US AQI" else f"{value:.1f}"]})
    start = past["time"].min()
    x = alt.X("time:T", title=None, scale=alt.Scale(domain=[start, target + pd.Timedelta(hours=4)]),
              axis=alt.Axis(format="%a %H:%M", labelAngle=0, tickCount=4, grid=False))
    y = alt.Y("value:Q", title=None, scale=alt.Scale(zero=False))
    observed = alt.Chart(past).mark_line(color="#0EA5E9", strokeWidth=2.2).encode(x=x, y=y)
    dashed = alt.Chart(link).mark_line(color=color, strokeDash=[5, 4], strokeWidth=2).encode(x=x, y=y)
    dot = alt.Chart(point).mark_point(filled=True, size=130, color=color, opacity=1).encode(x=x, y=y)
    label = alt.Chart(point).mark_text(align="right", dx=-10, dy=-14, fontSize=13,
                                       fontWeight="bold", color=LABEL).encode(
        x=x, y=y, text="text:N")
    return (observed + dashed + dot + label).properties(height=230)


def _card(label, value, sub):
    return (f'<div class="aw-card"><div class="aw-label">{label}</div>'
            f'<div class="aw-value">{value}</div><div class="aw-sub">{sub}</div></div>')


def render_overview(package, raw):
    fc = package["forecast"]
    f, now = fc["forecast"], fc["current"]
    issued = pd.Timestamp(fc["issued_from_local"][:16])
    target = pd.Timestamp(fc["forecast_for_local"][:16])
    color = aqi_color(f["aqi"])
    label = aqi_label(f["aqi"])

    st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)
    st.markdown(
        '<div class="aw-hero"><div><div class="aw-eyebrow">AgentWeather &middot; Karachi</div>'
        '<div class="aw-title">Weather and air quality, 24 hours ahead</div>'
        f'<div class="aw-meta">Latest data: {issued:%a %d %b, %H:%M} &nbsp;|&nbsp; '
        f'Forecast for: {target:%a %d %b, %H:%M} (Karachi time)</div></div>'
        f'<div class="aw-pill" style="background:{color}">{html.escape(label)} &middot; '
        f'AQI {f["aqi"]:.0f}</div></div>', unsafe_allow_html=True)

    for alert in package["alerts"]:
        render_alert(alert)


    if not package["alerts"]:
        st.success("No alerts: conditions are expected to be normal.")

    left, right = st.columns([1, 1.7], gap="large")
    with left:
        st.markdown(
            '<div class="aw-card aw-center"><div class="aw-label">Air quality tomorrow (US AQI)</div>'
            f'{gauge_svg(f["aqi"])}'
            f'<div style="margin-top:.2rem"><span class="aw-badge" style="background:{color}">'
            f'{html.escape(label)}</span></div>'
            f'<div class="aw-sub">Now: {now["aqi"]:.0f} ({signed(f["aqi"] - now["aqi"], 0)} by tomorrow)'
            '</div></div>', unsafe_allow_html=True)
    with right:
        cards = [
            _card("Temperature", f'{f["temperature_c"]:.1f} &deg;C',
                  f'Now: {now["temperature_c"]:.1f} &deg;C '
                  f'({signed(f["temperature_c"] - now["temperature_c"], 1)})'),
            _card("Humidity", f'{f["humidity_pct"]:.0f} %', humidity_label(f["humidity_pct"])),
            _card("UV index", f'{f["uv_index"]:.1f}', uv_label(f["uv_index"])),
            _card("Wind", f'{f["wind_speed_kmh"]:.1f} km/h',
                  f'From the {compass_name(f["wind_direction_deg"])} '
                  f'({f["wind_direction_deg"]:.0f}&deg;)'),
            _card("Chance of rain", f'{fc["rain_probability"]:.0%}', "Yes/no rain model"),
            _card("Expected rain", f'{f["precipitation_mm"]:.1f} mm',
                  "Amount is hard to predict"),
        ]
        st.markdown(f'<div class="aw-grid">{"".join(cards)}</div>', unsafe_allow_html=True)

    st.markdown('<div class="aw-h">What this means for you</div>', unsafe_allow_html=True)
    tips = "".join(
        f'<div class="aw-card"><div class="aw-adv-title">{title}</div>'
        f'<div class="aw-adv-text">{html.escape(text)}</div></div>'
        for title, text in advice_cards(f, fc["rain_probability"]))
    st.markdown(f'<div class="aw-advice">{tips}</div>', unsafe_allow_html=True)

    st.markdown('<div class="aw-h">Last 48 hours and tomorrow</div>', unsafe_allow_html=True)
    recent = raw.copy()
    recent["time"] = recent["time"].dt.tz_convert("Asia/Karachi").dt.tz_localize(None)
    recent = recent[recent["time"] >= recent["time"].max() - pd.Timedelta(hours=48)].set_index("time")
    col_a, col_b = st.columns(2, gap="large")
    with col_a:
        st.markdown("**US AQI**")
        series = recent["us_aqi"].dropna()
        st.altair_chart(outlook_chart(series, target, f["aqi"], color, "US AQI"), width="stretch")
    with col_b:
        st.markdown("**Temperature (°C)**")
        series = recent["temperature_2m"].dropna()
        st.altair_chart(outlook_chart(series, target, f["temperature_c"], "#F97316",
                                      "Temperature"), width="stretch")
    st.caption("Blue: what was measured. Dashed line and dot: the forecast for tomorrow.")

    st.markdown('<div class="aw-h">Weather report</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="aw-card aw-report">{html.escape(package["report"])}</div>',
                unsafe_allow_html=True)
    st.caption(f"Written by: {package['report_source']}  |  "
               f"Model trained until: {package['trained_until'][:16]} UTC")


EDA_CHARTS = [
    ("01_timeseries_overview.png", "Every variable over time",
     "Hourly values from October 2022 until today."),
    ("02_daily_cycle.png", "A typical day", "Average value for each hour of the day."),
    ("03_monthly_pattern.png", "A typical year", "Average value for each month."),
    ("04_distributions.png", "How the values are spread", "How often each value occurs."),
    ("05_correlation.png", "How the variables move together",
     "Values close to +1 or -1 mean a strong relationship."),
    ("06_wind_rose.png", "Wind direction and strength",
     "Which directions the wind blows from, and how strongly."),
    ("07_autocorrelation.png", "Does tomorrow repeat today?",
     "How similar a value is to the same value 24 hours earlier. Temperature and UV come back "
     "to about 0.95, AQI much less, which is why the model helps most for AQI."),
]


def _centered(text, size="1rem", weight=600, opacity=1.0):
    st.markdown(f"<div style='text-align:center;font-size:{size};font-weight:{weight};"
                f"opacity:{opacity};margin:0.5rem 0'>{html.escape(text)}</div>",
                unsafe_allow_html=True)


def render_eda(folder="reports/eda"):
    _centered("What the data looks like before any modelling", "1.3rem", 700)
    _centered("Hourly weather and air-quality observations for Karachi.", "0.9rem", 400, 0.7)
    for filename, title, caption in EDA_CHARTS:
        path = Path(folder) / filename
        if not path.exists():
            continue
        _centered(title, "1.05rem", 600)
        _, middle, _ = st.columns([1, 6, 1])
        with middle:
            st.image(str(path), width="stretch")
        _centered(caption, "0.85rem", 400, 0.65)


def _local(frame, column="time"):
    return frame[column].dt.tz_convert("Asia/Karachi").dt.strftime("%d %b, %H:%M")


def render_agent_panels(calls, failures, drift):
    st.markdown("**LLM calls**")
    if calls is None or calls.empty:
        st.info("No LLM calls stored yet.")
    else:
        done = int((calls["status"] == "ok").sum())
        cols = st.columns(4)
        cols[0].metric("Calls stored", len(calls))
        cols[1].metric("Succeeded", f"{done / len(calls):.0%}")
        cols[2].metric("Failed", len(calls) - done)
        cols[3].metric("Median response time", f"{calls['latency_ms'].median() / 1000:.1f} s")
        view = pd.DataFrame({"Time (Karachi)": _local(calls), "Agent": calls["agent"].str.capitalize(),
                             "Model": calls["model"], "Status": calls["status"].str.capitalize(),
                             "Response time (s)": (calls["latency_ms"] / 1000).round(1)})
        st.dataframe(view, hide_index=True, width="stretch")

    st.markdown("**Failed agent calls**")
    if failures is None or failures.empty:
        st.success("No failed LLM calls have been recorded.")
    else:
        view = pd.DataFrame({"Time (Karachi)": _local(failures), "Agent": failures["agent"].str.capitalize(),
                             "Model": failures["model"], "Error": failures["error"],
                             "Fallback used": failures["fallback"].str.replace("_", " ")})
        st.dataframe(view, hide_index=True, width="stretch")

    st.markdown("**Drift checks**")
    if drift is None or drift.empty:
        st.info("No drift checks stored yet.")
    else:
        flagged = drift[drift["drifted"].astype(bool)]
        cols = st.columns(3)
        cols[0].metric("Checks stored", drift["time"].nunique())
        cols[1].metric("Drift events", len(flagged))
        cols[2].metric("Last check", _local(drift.head(1)).iloc[0])
        if flagged.empty:
            st.success("No drift events recorded.")
        else:
            view = pd.DataFrame({
                "Time (Karachi)": _local(flagged),
                "Type": flagged["drift_type"].str.capitalize(),
                "Metric": flagged["metric"].map(PRETTY_NAMES).fillna(flagged["metric"]),
                "Score": flagged["score"].round(2), "Threshold": flagged["threshold"].round(2),
                "Action taken": flagged["action"].str.replace("_", " ").str.capitalize()})
            st.dataframe(view, hide_index=True, width="stretch")
        st.caption("Data drift uses PSI (a score of 0.25 or more is a significant shift). Model "
                   "drift compares the recent AQI error with the error on the test period.")

FAMILY_MODELS = {
    "naive": "Naive (same as 24 h ago)",
    "sarimax": "SARIMAX",
    "ridge_res": "Ridge regression",
    "hgb_res": "Gradient boosting",
    "mlp": "Neural network (MLP)",
    "lstm": "LSTM",
}


def render_families(path="reports/model_families.csv"):
    file = Path(path)
    if not file.exists():
        return
    data = pd.read_csv(file)
    data["target"] = data["target"].map(PRETTY_NAMES)
    data["model"] = data["model"].map(FAMILY_MODELS)
    st.markdown("**Model families compared**")
    st.write("Statistical (SARIMAX), classical machine learning (Ridge, gradient boosting), "
             "a scikit-learn neural network and a deep-learning LSTM, all tested on the same "
             "2026 forecasts. Each number is how much better the model is than the naive "
             "baseline, in percent (higher is better, negative means worse).")
    gain = data[data["model"] != FAMILY_MODELS["naive"]].pivot(
        index="model", columns="target", values="vs_naive_pct")
    gain = gain.reindex([m for m in FAMILY_MODELS.values() if m in gain.index]).round(1)
    gain.index.name = "Model"
    gain.columns.name = None
    st.dataframe(gain, column_config={
        c: st.column_config.NumberColumn(c, format="%.1f") for c in gain.columns})
    with st.expander("Full results (RMSE, MAE, R²)"):
        full = data.rename(columns={
            "family": "Family", "model": "Model", "target": "Target", "R2": "R²",
            "naive_RMSE": "Naive RMSE", "vs_naive_pct": "Better than naive (%)",
            "n": "Forecasts"})
        st.dataframe(full, hide_index=True)
    st.caption("Evaluated at every sixth hour of 2026. SARIMAX and the LSTM were run as local "
               "experiments, the deployed models are the best of the others.")


AUDIENCE_LABELS = {
    "general_public": "General public",
    "sensitive_groups": "Sensitive groups",
    "outdoor_workers": "Outdoor workers",
}
ALERT_TITLES = {
    "air_quality": "Air quality", "heat": "Heat", "cold": "Cold", "humid_heat": "Humid heat",
    "dry_air": "Dry air", "uv": "UV index", "wind": "Wind", "rain": "Rain",
}


def render_alert(alert):
    {"critical": st.error, "warning": st.warning}.get(alert["severity"], st.info)(alert["message"])
    audiences = alert.get("audiences")
    if audiences:
        with st.expander("What this means for each group"):
            for key, label in AUDIENCE_LABELS.items():
                if key in audiences:
                    item = audiences[key]
                    st.markdown(f"**{label}** ({item['severity']}): {item['advice']}")


def render_alert_table(alerts):
    st.markdown("**Current alerts by group**")
    rows = []
    for alert in alerts:
        for key, label in AUDIENCE_LABELS.items():
            item = alert.get("audiences", {}).get(key)
            if item:
                rows.append({"Alert": ALERT_TITLES.get(alert["type"], alert["type"]),
                             "Group": label, "Level": item["severity"].capitalize(),
                             "What to do": item["advice"]})
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True)
    else:
        st.caption("No alerts for any group right now.")