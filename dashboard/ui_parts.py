import html
import math
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from src.config import PRETTY_NAMES
from src.labels import METRIC_COLUMNS, MODEL_NAMES
from theme import line_colors, palette, style_chart

LOCAL_TZ = "Asia/Karachi"
AQI_BANDS = [(0, 50, "#2ECC71"), (50, 100, "#D4AC0D"), (100, 150, "#E67E22"),
             (150, 200, "#E74C3C"), (200, 300, "#8E44AD")]
COMPASS_NAMES = ["north", "north-east", "east", "south-east",
                 "south", "south-west", "west", "north-west"]
AUDIENCES = {"General public": "general_public", "Sensitive groups": "sensitive_groups",
             "Outdoor workers": "outdoor_workers"}
AUDIENCE_LABELS = {value: key for key, value in AUDIENCES.items()}
ALERT_TITLES = {"air_quality": "Air quality", "heat": "Heat", "cold": "Cold", "humid_heat": "Humid heat",
                "dry_air": "Dry air", "uv": "UV index", "wind": "Wind", "rain": "Rain"}
SEVERITY_RANK = {"info": 1, "warning": 2, "critical": 3}
FAMILY_MODELS = {"naive": "Naive (same as 24 h ago)", "sarimax": "SARIMAX", "ridge_res": "Ridge regression",
                 "hgb_res": "Gradient boosting", "mlp": "Neural network (MLP)", "lstm": "LSTM"}


def esc(value):
    return html.escape(str(value))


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


def html_table(frame, number_cols=(), gain_cols=(), digits=2):
    head = "".join(f'<th class="{"num" if c in number_cols else ""}">{esc(c)}</th>' for c in frame.columns)
    rows = []
    for _, row in frame.iterrows():
        cells = []
        for column in frame.columns:
            value = row[column]
            if column in number_cols:
                missing = pd.isna(value)
                text = "n/a" if missing else f"{value:.{digits}f}"
                tone = ""
                if column in gain_cols and not missing:
                    tone = " pos" if value > 0 else " neg" if value < 0 else ""
                cells.append(f'<td class="num{tone}">{text}</td>')
            else:
                cells.append(f"<td>{esc(value)}</td>")
        rows.append(f'<tr>{"".join(cells)}</tr>')
    st.markdown(f'<div class="aw-scroll"><table class="aw-table"><thead><tr>{head}</tr></thead>'
                f'<tbody>{"".join(rows)}</tbody></table></div>', unsafe_allow_html=True)


def card(label, value, note="", accent=None):
    style = f' style="border-top-color:{accent}"' if accent else ""
    return (f'<div class="aw-card top"{style}><div class="aw-label">{label}</div>'
            f'<div class="aw-value">{value}</div><div class="aw-note">{note}</div></div>')


def cards(items, wide=False):
    st.markdown(f'<div class="aw-grid{" wide" if wide else ""}">{"".join(items)}</div>',
                unsafe_allow_html=True)


def heading(text):
    st.markdown(f'<div class="aw-h">{esc(text)}</div>', unsafe_allow_html=True)


def note(text):
    st.markdown(f'<div class="aw-note">{esc(text)}</div>', unsafe_allow_html=True)


def age_text(hours):
    if hours < 1:
        return "just now"
    if hours < 48:
        return f"{hours:.0f} h ago"
    return f"{hours / 24:.0f} days ago"


def freshness(issued):
    p = palette()
    now = pd.Timestamp.now(tz=LOCAL_TZ).tz_localize(None)
    hours = max((now - issued).total_seconds() / 3600, 0)
    if hours <= 6:
        return p["good"], f"Live data, updated {age_text(hours)}"
    if hours <= 30:
        return p["warn"], f"Updated {age_text(hours)}"
    return p["bad"], f"Data is {age_text(hours).replace(' ago', '')} old"


def badge(color, text):
    return f'<span class="aw-badge"><span class="aw-dot" style="background:{color}"></span>{esc(text)}</span>'


def page_header(eyebrow, title, subtitle="", badge_html=""):
    sub = f'<div class="aw-sub">{esc(subtitle)}</div>' if subtitle else ""
    st.markdown(f'<div class="aw-page-head"><div><div class="aw-eyebrow">{esc(eyebrow)}</div>'
                f'<div class="aw-title">{esc(title)}</div>{sub}</div>{badge_html}</div>',
                unsafe_allow_html=True)


def group_advice(f, rain_probability, audience):
    if audience == "general_public":
        return advice_cards(f, rain_probability)
    aqi, uv, temp = f["aqi"], f["uv_index"], f["temperature_c"]
    humidity, wind = f["humidity_pct"], f["wind_speed_kmh"]
    if audience == "sensitive_groups":
        if aqi <= 50:
            air = "Air is clean. Normal outdoor activity is fine."
        elif aqi <= 100:
            air = ("Air is acceptable, but unusually sensitive people may notice symptoms. Keep reliever "
                   "medication at hand and keep hard outdoor efforts short.")
        elif aqi <= 150:
            air = ("Children, older adults and people with asthma, heart or lung conditions should avoid long "
                   "or heavy outdoor activity. Keep medication at hand.")
        elif aqi <= 200:
            air = "Stay indoors where possible, keep windows closed and skip outdoor exercise."
        else:
            air = "Stay indoors and avoid all outdoor exertion."
        if uv < 3:
            sun = "Low UV. Normal outdoor time is fine."
        elif uv < 6:
            sun = "Children and older adults should wear sunscreen and a hat, and prefer shade at midday."
        else:
            sun = ("Strong UV. Keep children and older adults in the shade around midday and limit "
                   "time in direct sun.")
        if humidity < 30:
            breathing = "Dry air can irritate the nose, throat and skin. Drink water and keep indoor air moist."
        elif humidity >= 70 or temp >= 33:
            breathing = "Hot, humid conditions are hard on the heart and lungs. Stay cool and avoid afternoon heat."
        else:
            breathing = "Humidity is comfortable for breathing."
        if rain_probability >= 0.5:
            weather = "Rain is likely. Dress warmly, carry an umbrella and avoid damp, cold air if it triggers symptoms."
        elif temp < 15:
            weather = "Cold air can trigger asthma. Cover the nose and mouth when outdoors."
        else:
            weather = "No special weather risk expected."
        return [("Air quality", air), ("Sun", sun), ("Breathing comfort", breathing), ("Weather risks", weather)]

    if aqi <= 100:
        air = "Air is fine for normal outdoor work."
    elif aqi <= 150:
        air = "Use a mask (N95 or similar) for long or dusty tasks and take breaks indoors if you feel symptoms."
    elif aqi <= 200:
        air = ("Limit heavy physical work outdoors. Wear an N95 mask and rotate tasks so nobody is exposed "
               "for long.")
    else:
        air = "Avoid heavy outdoor work. Use proper respirators if the work cannot stop."
    if uv < 3:
        sun = "Low UV. No special protection needed."
    elif uv < 6:
        sun = "Moderate UV. Wear a hat and sunscreen."
    elif uv < 8:
        sun = ("High UV. Wear a hat, long sleeves and sunscreen, reapply every 2 hours and plan shade breaks. "
               "Do heavy tasks early morning or late afternoon.")
    else:
        sun = "Very strong UV. Avoid heavy work at midday, cover up and take frequent shade breaks."
    if temp >= 38:
        heat = ("Extreme heat. Stop heavy work at midday, drink water every 15 to 20 minutes and rest "
                "in the shade.")
    elif temp >= 32:
        heat = "Hot. Drink water every 20 minutes and take regular shade breaks."
    elif temp >= 25:
        heat = "Warm. Keep water at hand and drink regularly."
    elif temp < 15:
        heat = "Cold. Wear layers and keep hands and ears warm."
    else:
        heat = "Comfortable working temperature. Keep drinking water."
    if wind >= 40:
        wind_rain = "Strong wind. Secure loose materials and take extra care at height and around cranes."
    elif rain_probability >= 0.5:
        wind_rain = "Rain is likely. Protect equipment and watch for slippery surfaces and electrical hazards."
    elif wind >= 25:
        wind_rain = "Breezy. Secure light materials and cover dusty loads."
    else:
        wind_rain = "Wind and rain should not disturb work."
    return [("Air quality", air), ("Sun", sun), ("Heat and water", heat), ("Wind and rain", wind_rain)]


def risk_badge(items, audience):
    p = palette()
    top = max((SEVERITY_RANK[item["severity"]] for item in items), default=0)
    level, color = {0: ("Low", p["good"]), 1: ("Low", p["good"]), 2: ("Elevated", p["warn"]),
                    3: ("High", p["bad"])}[top]
    return badge(color, f"Risk for {AUDIENCE_LABELS[audience].lower()}: {level}")


def alerts_for(alerts, audience):
    items = []
    for alert in alerts:
        detail = alert.get("audiences", {}).get(audience)
        if detail:
            items.append({"title": ALERT_TITLES.get(alert["type"], alert["type"]),
                          "severity": detail["severity"], "message": alert["message"],
                          "advice": detail["advice"]})
    return sorted(items, key=lambda item: -SEVERITY_RANK[item["severity"]])


def alert_box(item):
    return (f'<div class="aw-alert {item["severity"]}"><div><div class="aw-alert-title">'
            f'{esc(item["title"])} &middot; {esc(item["severity"])}</div>'
            f'<div class="aw-alert-msg">{esc(item["message"])}</div>'
            f'<div class="aw-alert-adv">{esc(item["advice"])}</div></div></div>')


def show_alerts(items, audience, limit=None):
    shown = items[:limit] if limit else items
    if not shown:
        st.markdown(f'<div class="aw-calm">No alerts for {esc(AUDIENCE_LABELS[audience].lower())}. '
                    'Conditions are expected to be normal.</div>', unsafe_allow_html=True)
        return
    st.markdown("".join(alert_box(item) for item in shown), unsafe_allow_html=True)
    if limit and len(items) > limit:
        note(f"{len(items) - limit} more alert(s) on the Alerts and report page.")


def show_chart(chart):
    st.altair_chart(style_chart(chart), width="stretch", theme=None)


def line_chart(frame, height=250):
    long = frame.reset_index().melt(frame.index.name or "index", var_name="series", value_name="value")
    time_col = long.columns[0]
    many = frame.shape[1] > 1
    chart = alt.Chart(long).mark_line(strokeWidth=2.2).encode(
        x=alt.X(f"{time_col}:T", title=None, axis=alt.Axis(format="%d %b", labelAngle=0, tickCount=4)),
        y=alt.Y("value:Q", title=None, scale=alt.Scale(zero=False)),
        color=alt.Color("series:N", scale=alt.Scale(range=line_colors()),
                        legend=alt.Legend(title=None) if many else None),
        tooltip=[alt.Tooltip(f"{time_col}:T", title="Time", format="%d %b %H:%M"),
                 alt.Tooltip("series:N", title="Series"), alt.Tooltip("value:Q", format=".1f")])
    return chart.properties(height=height)


def outlook_chart(history, target, value, color, title):
    p = palette()
    past = history.rename("value").reset_index()
    past.columns = ["time", "value"]
    last_time, last_value = history.index[-1], float(history.iloc[-1])
    link = pd.DataFrame({"time": [last_time, target], "value": [last_value, value]})
    text = f"{value:.0f}" if title == "US AQI" else f"{value:.1f}"
    point = pd.DataFrame({"time": [target], "value": [value], "text": [text]})
    x = alt.X("time:T", title=None, scale=alt.Scale(domain=[past["time"].min(), target + pd.Timedelta(hours=5)]),
              axis=alt.Axis(format="%a %H:%M", labelAngle=0, tickCount=3, grid=False))
    y = alt.Y("value:Q", title=None, scale=alt.Scale(zero=False))
    observed = alt.Chart(past).mark_line(color=p["line"], strokeWidth=2.2).encode(x=x, y=y)
    dashed = alt.Chart(link).mark_line(color=color, strokeDash=[5, 4], strokeWidth=2).encode(x=x, y=y)
    dot = alt.Chart(point).mark_point(filled=True, size=130, color=color, opacity=1).encode(x=x, y=y)
    label = alt.Chart(point).mark_text(align="right", dx=-10, dy=-14, fontSize=13, fontWeight="bold",
                                       color=p["text"]).encode(x=x, y=y, text="text:N")
    return (observed + dashed + dot + label).properties(height=220)


def render_overview(package, raw, audience):
    p = palette()
    fc = package["forecast"]
    f, now = fc["forecast"], fc["current"]
    issued = pd.Timestamp(fc["issued_from_local"][:16])
    target = pd.Timestamp(fc["forecast_for_local"][:16])
    color = aqi_color(f["aqi"])
    label = aqi_label(f["aqi"])
    dot, fresh = freshness(issued)

    items = alerts_for(package["alerts"], audience)
    badges = ('<div style="display:flex;gap:8px;flex-wrap:wrap">'
              f'{risk_badge(items, audience)}{badge(dot, fresh)}</div>')
    page_header("Karachi · next 24 hours", "Weather and air quality tomorrow",
                f"Forecast for {target:%A %d %b, %H:%M} (Karachi time), made from data up to "
                f"{issued:%a %d %b, %H:%M}.", badges)

    heading(f"Alerts for {AUDIENCE_LABELS[audience].lower()}")
    show_alerts(items, audience, limit=3)
    st.markdown('<div style="height:.7rem"></div>', unsafe_allow_html=True)

    left, right = st.columns([1, 1.7], gap="large")
    with left:
        st.markdown(
            '<div class="aw-card top aw-center"><div class="aw-label">Air quality tomorrow (US AQI)</div>'
            f'{gauge_svg(f["aqi"])}'
            f'<div style="margin-top:.2rem"><span class="aw-pill" style="background:{color}">'
            f'{esc(label)}</span></div>'
            f'<div class="aw-note">Now: {now["aqi"]:.0f} ({signed(f["aqi"] - now["aqi"], 0)} by tomorrow)'
            '</div></div>', unsafe_allow_html=True)
    with right:
        cards([
            card("Temperature", f'{f["temperature_c"]:.1f} <small>&deg;C</small>',
                 f'Now {now["temperature_c"]:.1f} &deg;C ({signed(f["temperature_c"] - now["temperature_c"], 1)})',
                 "#F97316"),
            card("Humidity", f'{f["humidity_pct"]:.0f} <small>%</small>', humidity_label(f["humidity_pct"]),
                 "#38BDF8"),
            card("UV index", f'{f["uv_index"]:.1f}', uv_label(f["uv_index"]), "#FBBF24"),
            card("Wind", f'{f["wind_speed_kmh"]:.1f} <small>km/h</small>',
                 f'From the {compass_name(f["wind_direction_deg"])} ({f["wind_direction_deg"]:.0f}&deg;)',
                 "#34D399"),
            card("Chance of rain", f'{fc["rain_probability"]:.0%}', "Yes/no rain model", "#818CF8"),
            card("Expected rain", f'{f["precipitation_mm"]:.1f} <small>mm</small>',
                 "Amount is hard to predict", "#A78BFA"),
        ])

    heading(f"What this means for {AUDIENCE_LABELS[audience].lower()}")
    tips = "".join(f'<div class="aw-card"><div class="aw-advice-t">{esc(title)}</div>'
                   f'<div class="aw-advice-x">{esc(text)}</div></div>'
                   for title, text in group_advice(f, fc["rain_probability"], audience))
    st.markdown(f'<div class="aw-grid wide">{tips}</div>', unsafe_allow_html=True)

    heading("Last 48 hours and tomorrow")
    recent = raw.copy()
    recent["time"] = recent["time"].dt.tz_convert(LOCAL_TZ).dt.tz_localize(None)
    recent = recent[recent["time"] >= recent["time"].max() - pd.Timedelta(hours=48)].set_index("time")
    col_a, col_b = st.columns(2, gap="large")
    with col_a:
        st.markdown("**US AQI**")
        show_chart(outlook_chart(recent["us_aqi"].dropna(), target, f["aqi"], color, "US AQI"))
    with col_b:
        st.markdown("**Temperature (°C)**")
        show_chart(outlook_chart(recent["temperature_2m"].dropna(), target, f["temperature_c"],
                                 p["line2"], "Temperature"))
    note("Solid line: what was measured. Dashed line and dot: the forecast for tomorrow.")


def render_recent(raw):
    page_header("Observations", "Last 7 days", "Hourly measurements for Karachi, in local time.")
    options = {"AQI and PM2.5": ["us_aqi", "pm2_5"], "Temperature (°C)": ["temperature_2m"],
               "Humidity (%)": ["relative_humidity_2m"], "Wind speed (km/h)": ["wind_speed_10m"]}
    choice = st.radio("Metric", list(options), horizontal=True, label_visibility="collapsed")
    frame = raw.copy()
    frame["time"] = frame["time"].dt.tz_convert(LOCAL_TZ).dt.tz_localize(None)
    recent = frame[frame["time"] >= frame["time"].max() - pd.Timedelta(days=7)].set_index("time")
    columns = options[choice]
    first = recent[columns[0]].dropna()
    cards([card("Latest", f"{first.iloc[-1]:.1f}"), card("Lowest", f"{first.min():.1f}"),
           card("Highest", f"{first.max():.1f}"), card("Average", f"{first.mean():.1f}")])
    st.write("")
    show_chart(line_chart(recent[columns].rename(columns=PRETTY_NAMES), height=300))


def alert_table(alerts):
    rows = []
    for alert in alerts:
        for key, name in AUDIENCE_LABELS.items():
            detail = alert.get("audiences", {}).get(key)
            if detail:
                rows.append({"Alert": ALERT_TITLES.get(alert["type"], alert["type"]), "Group": name,
                             "Level": detail["severity"].capitalize(), "What to do": detail["advice"]})
    if rows:
        html_table(pd.DataFrame(rows))
    else:
        note("No alerts for any group right now.")


def render_alerts_page(package, audience):
    page_header("Alert agent and weather report agent", "Alerts and report",
                "Alerts are rule-based and worded for each group. Pick your group in the sidebar.")
    heading(f"Alerts for {AUDIENCE_LABELS[audience].lower()}")
    show_alerts(alerts_for(package["alerts"], audience), audience)

    heading("All groups at a glance")
    alert_table(package["alerts"])

    heading("Weather report")
    st.markdown(f'<div class="aw-card aw-report">{esc(package["report"])}</div>', unsafe_allow_html=True)
    note(f"Written by: {package['report_source']}  |  Model trained until: {package['trained_until'][:16]} UTC")


EDA_CHARTS = [
    ("01_timeseries_overview.png", "Every variable over time", "Hourly values from October 2022 until today."),
    ("02_daily_cycle.png", "A typical day", "Average value for each hour of the day."),
    ("03_monthly_pattern.png", "A typical year", "Average value for each month."),
    ("04_distributions.png", "How the values are spread", "How often each value occurs."),
    ("05_correlation.png", "How the variables move together",
     "Values close to +1 or -1 mean a strong relationship."),
    ("06_wind_rose.png", "Wind direction and strength", "Which directions the wind blows from, and how strongly."),
    ("07_autocorrelation.png", "Does tomorrow repeat today?",
     "How similar a value is to the same value 24 hours earlier. Temperature and UV come back "
     "to about 0.95, AQI much less, which is why the model helps most for AQI."),
]


def render_eda(folder="reports/eda"):
    page_header("Before any modelling", "Data exploration",
                "Hourly weather and air-quality observations for Karachi.")
    for filename, title, caption in EDA_CHARTS:
        path = Path(folder) / filename
        if not path.exists():
            continue
        heading(title)
        st.markdown('<div class="aw-img">', unsafe_allow_html=True)
        st.image(str(path), width="stretch")
        st.markdown('</div>', unsafe_allow_html=True)
        note(caption)


def render_quality():
    page_header("Evaluation", "Model quality",
                "Test results on 2026 data the models never saw, compared with a naive baseline "
                "(the same value as 24 hours ago).")
    metrics = pd.read_csv("reports/metrics_test.csv")
    table = metrics[["target", "model", "rmse", "naive_rmse", "rmse_gain_pct", "mae", "r2"]].copy()
    table["target"] = table["target"].str.replace("target_", "", regex=False).map(PRETTY_NAMES)
    table["model"] = table["model"].map(MODEL_NAMES).fillna(table["model"])
    table = table.rename(columns=METRIC_COLUMNS)
    gain = METRIC_COLUMNS["rmse_gain_pct"]
    aqi = metrics.loc[metrics["target"] == "target_us_aqi"].iloc[0]
    cards([card("AQI error (RMSE)", f'{aqi["rmse"]:.2f}', f'Naive baseline: {aqi["naive_rmse"]:.2f}'),
           card("AQI improvement", f'{aqi["rmse_gain_pct"]:.1f} <small>%</small>', "Better than naive"),
           card("Targets beating naive", f'{int((table[gain] > 0).sum())} of {len(table)}',
                "Lower RMSE than the baseline")])
    heading("Results per forecast")
    html_table(table, number_cols=["RMSE", "Naive RMSE", gain, "MAE", "R²"], gain_cols=[gain])
    note("R² is not reported for wind direction because it is a circular angle. Rainfall in mm has "
         "no real skill (R² below zero), so the rain yes/no model below is the useful one for rain.")

    heading("Rain (yes/no) on the same test window")
    rain = pd.read_csv("reports/rain_test.csv")
    rain["model"] = rain["model"].replace({"ridge": "Logistic regression"})
    rain = rain.rename(columns={
        "model": "Model", "threshold": "Decision threshold", "base_rate": "How often it rains",
        "pr_auc": "PR-AUC", "roc_auc": "ROC-AUC", "brier": "Brier score", "precision": "Precision",
        "recall": "Recall", "naive_precision": "Naive precision", "naive_recall": "Naive recall"})
    html_table(rain, number_cols=[c for c in rain.columns if c != "Model"], digits=3)
    render_families()


def render_families(path="reports/model_families.csv"):
    file = Path(path)
    if not file.exists():
        return
    data = pd.read_csv(file)
    data["target"] = data["target"].map(PRETTY_NAMES)
    data["model"] = data["model"].map(FAMILY_MODELS)
    heading("Model families compared")
    note("Statistical (SARIMAX), classical machine learning (Ridge, gradient boosting), a neural "
         "network and a deep-learning LSTM, all tested on the same 2026 forecasts. Each number is "
         "how much better the model is than the naive baseline, in percent (negative means worse).")
    gain = data[data["model"] != FAMILY_MODELS["naive"]].pivot(index="model", columns="target",
                                                              values="vs_naive_pct")
    gain = gain.reindex([m for m in FAMILY_MODELS.values() if m in gain.index]).reset_index()
    gain.columns.name = None
    gain = gain.rename(columns={"model": "Model"})
    html_table(gain, number_cols=[c for c in gain.columns if c != "Model"],
               gain_cols=[c for c in gain.columns if c != "Model"], digits=1)
    with st.expander("Full results (RMSE, MAE, R²)"):
        full = data.rename(columns={"family": "Family", "model": "Model", "target": "Target", "R2": "R²",
                                    "naive_RMSE": "Naive RMSE", "vs_naive_pct": "Better than naive (%)",
                                    "n": "Forecasts"})
        html_table(full, number_cols=["RMSE", "MAE", "R²", "Naive RMSE", "Better than naive (%)"])
    note("Evaluated at every sixth hour of 2026. SARIMAX and the LSTM were run as local experiments, "
         "the deployed models are the best of the others.")


def importance_chart(series):
    p = palette()
    data = pd.DataFrame({"feature": series.index, "value": series.values})
    base = alt.Chart(data).encode(
        y=alt.Y("feature:N", sort=None, title=None, axis=alt.Axis(labelLimit=260, labelFontSize=12)),
        x=alt.X("value:Q", title="Average effect on predicted AQI", axis=alt.Axis(grid=False),
                scale=alt.Scale(domain=[0, series.max() * 1.18])))
    bars = base.mark_bar(color=p["line"], cornerRadiusEnd=4)
    labels = base.mark_text(align="left", dx=4, fontSize=12, color=p["muted"]).encode(
        text=alt.Text("value:Q", format=".1f"))
    return (bars + labels).properties(height=28 * len(series) + 40)


def lime_chart(table):
    p = palette()
    low = min(table["weight"].min(), 0)
    span = table["weight"].max() - low
    base = alt.Chart(table).encode(
        y=alt.Y("rule:N", sort=None, title=None, axis=alt.Axis(labelLimit=260, labelFontSize=12)),
        x=alt.X("weight:Q", title="Effect on predicted AQI", axis=alt.Axis(grid=False),
                scale=alt.Scale(domain=[low - 0.15 * span, table["weight"].max() + 0.15 * span])))
    bars = base.mark_bar(cornerRadiusEnd=4).encode(color=alt.condition(
        alt.datum.weight > 0, alt.value(p["good"]), alt.value(p["bad"])))
    up = base.mark_text(align="left", dx=4, fontSize=12, color=p["muted"]).encode(
        text=alt.Text("weight:Q", format="+.1f")).transform_filter(alt.datum.weight > 0)
    down = base.mark_text(align="right", dx=-4, fontSize=12, color=p["muted"]).encode(
        text=alt.Text("weight:Q", format="+.1f")).transform_filter(alt.datum.weight <= 0)
    return (bars + up + down).properties(height=32 * len(table) + 40)


def render_explain():
    page_header("SHAP and LIME", "What drives the AQI forecast",
                "Left: which inputs matter most overall. Right: why the latest forecast came out as it did.")
    left, right = st.columns(2, gap="large")
    with left:
        heading("Overall importance (SHAP)")
        shap_top = pd.read_csv("reports/explain/shap_aqi_top20.csv", index_col=0)["mean_abs_shap"].head(12)
        show_chart(importance_chart(shap_top))
        note("Average effect of each input on the AQI forecast, tested on 2026 data.")
    with right:
        lime = pd.read_csv("reports/explain/lime_aqi_latest.csv")
        heading("This forecast explained (LIME)")
        show_chart(lime_chart(lime))
        note(f"Forecast made from data up to {lime['row_time'].iloc[0]} UTC. "
             "Green pushes AQI up, red pushes it down.")


def render_check(pairs):
    page_header("Forecast log", "Forecast vs actual",
                "Logged forecasts compared with what was measured once the hour had passed.")
    if pairs is None or pairs.empty:
        st.markdown('<div class="aw-calm">No logged forecast has reached its target hour yet. '
                    'Check back in a few hours.</div>', unsafe_allow_html=True)
        return
    mae_model = (pairs["aqi_pred"] - pairs["aqi_actual"]).abs().mean()
    mae_naive = (pairs["aqi_naive"] - pairs["aqi_actual"]).abs().mean()
    cards([card("Forecasts compared", len(pairs), "Naive = value 24 h earlier"),
           card("AQI error, model (MAE)", f"{mae_model:.1f}"),
           card("AQI error, naive (MAE)", f"{mae_naive:.1f}")])
    view = pairs.copy()
    view["time"] = view["forecast_for"].dt.tz_convert(LOCAL_TZ).dt.tz_localize(None)
    view = view.set_index("time")
    for title, name in [("US AQI", "aqi"), ("Temperature (°C)", "temperature_c")]:
        heading(f"{title}: forecast vs actual")
        show_chart(line_chart(view[[f"{name}_pred", f"{name}_actual"]].rename(
            columns={f"{name}_pred": "Forecast", f"{name}_actual": "Actual"})))


def _local(frame, column="time"):
    return frame[column].dt.tz_convert(LOCAL_TZ).dt.strftime("%d %b, %H:%M")


def pretty_log(rows):
    log = pd.DataFrame(rows)
    if log.empty:
        return log
    log["time"] = (pd.to_datetime(log["time"], utc=True).dt.tz_convert(LOCAL_TZ).dt.strftime("%d %b, %H:%M:%S"))
    log["agent"] = log["agent"].str.capitalize()
    log["level"] = log["level"].str.capitalize()
    return log[["time", "agent", "level", "message"]].rename(columns={
        "time": "Time (Karachi)", "agent": "Agent", "level": "Level", "message": "Message"})


def render_agents(package, calls, failures, drift, run_drift):
    page_header("Agent activity", "Agents and drift",
                "What the agents did, which calls failed and what the drift checks found.")
    heading("Alerts raised by the alert agent")
    alert_table(package["alerts"])

    heading("Latest run")
    log = pretty_log(package["log"])
    if log.empty:
        note("The agents produced no log lines in this run.")
    else:
        html_table(log)

    heading("LLM calls")
    if calls is None or calls.empty:
        st.markdown('<div class="aw-calm">No LLM calls stored yet.</div>', unsafe_allow_html=True)
    else:
        done = int((calls["status"] == "ok").sum())
        cards([card("Calls stored", len(calls)), card("Succeeded", f"{done / len(calls):.0%}"),
               card("Failed", len(calls) - done),
               card("Median response", f"{calls['latency_ms'].median() / 1000:.1f} <small>s</small>")])
        st.write("")
        html_table(pd.DataFrame({"Time (Karachi)": _local(calls), "Agent": calls["agent"].str.capitalize(),
                                 "Model": calls["model"], "Status": calls["status"].str.capitalize(),
                                 "Response time (s)": (calls["latency_ms"] / 1000).round(1)}),
                   number_cols=["Response time (s)"], digits=1)

    heading("Failed agent calls")
    if failures is None or failures.empty:
        st.markdown('<div class="aw-calm">No failed LLM calls have been recorded.</div>', unsafe_allow_html=True)
    else:
        html_table(pd.DataFrame({"Time (Karachi)": _local(failures), "Agent": failures["agent"].str.capitalize(),
                                 "Model": failures["model"], "Error": failures["error"],
                                 "Fallback used": failures["fallback"].str.replace("_", " ")}))

    heading("Drift checks")
    if drift is None or drift.empty:
        st.markdown('<div class="aw-calm">No drift checks stored yet.</div>', unsafe_allow_html=True)
    else:
        flagged = drift[drift["drifted"].astype(bool)]
        cards([card("Checks stored", drift["time"].nunique()), card("Drift events", len(flagged)),
               card("Last check", _local(drift.head(1)).iloc[0])])
        st.write("")
        if flagged.empty:
            st.markdown('<div class="aw-calm">No drift events recorded.</div>', unsafe_allow_html=True)
        else:
            html_table(pd.DataFrame({
                "Time (Karachi)": _local(flagged), "Type": flagged["drift_type"].str.capitalize(),
                "Metric": flagged["metric"].map(PRETTY_NAMES).fillna(flagged["metric"]),
                "Score": flagged["score"], "Threshold": flagged["threshold"],
                "Action taken": flagged["action"].str.replace("_", " ").str.capitalize()}),
                number_cols=["Score", "Threshold"])
        note("Data drift uses PSI (0.25 or more is a significant shift). Model drift compares the recent "
             "AQI error with the error on the test period.")

    heading("Run a drift check")
    if st.button("Run drift check (about a minute)"):
        with st.spinner("Comparing recent data and accuracy with the training period ..."):
            result = run_drift({})
        retrain = (result.get("drift") or {}).get("retrain")
        st.markdown(f'<div class="aw-calm">Retraining recommended: <b>{"yes" if retrain else "no"}</b></div>',
                    unsafe_allow_html=True)
        psi = (result.get("drift") or {}).get("data", {}).get("psi", {})
        if psi:
            html_table(pd.DataFrame({"Metric": [PRETTY_NAMES.get(k, k) for k in psi], "PSI": list(psi.values())}),
                       number_cols=["PSI"])
        log = pretty_log(result["log"])
        if not log.empty:
            html_table(log)


def render_status(info, package, summary):
    page_header("Model registry and automation", "Model status")
    trained = pd.to_datetime(package["trained_until"], utc=True)
    age_days = (pd.Timestamp.now(tz="UTC") - trained).days
    cards([card("Model version", f"v{info['version']}" if info else "n/a"),
           card("Trained on data until", trained.strftime("%d %b %Y")),
           card("Age of training data", f"{age_days} <small>day{'s' if age_days != 1 else ''}</small>"),
           card("Versions in registry", info["n_versions"] if info else "n/a")])
    if info and info["registered"]:
        note(f"Latest version registered at: {info['registered'][:19]} UTC")

    heading("Forecast log")
    if summary is None:
        st.markdown('<div class="aw-calm">Forecast log is not reachable right now.</div>', unsafe_allow_html=True)
    elif summary["count"] == 0:
        st.markdown('<div class="aw-calm">No forecasts logged yet.</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="aw-card">{summary["count"]} forecasts stored (from '
                    f'{summary["first"]:%d %b %H:%M} to {summary["last"]:%d %b %H:%M} UTC). They are compared '
                    'with real observations once the forecast time has passed.</div>', unsafe_allow_html=True)

    heading("Automation")
    steps = [("Scheduled run", "Fetch new data, update the feature store and log the 24 h forecast."),
             ("Daily check", "The drift agent compares recent data with the training period and the model's "
                             "accuracy with its test score."),
             ("Retraining triggers", "Drift detected, or the model is 7 days old."),
             ("Safety gate", "A new model is trained without the last 7 days. It must beat the naive baseline on "
                             "those days, and must not be worse than the current model, before it replaces it.")]
    st.markdown('<div class="aw-grid wide">' + "".join(
        f'<div class="aw-card"><div class="aw-advice-t">{esc(t)}</div><div class="aw-advice-x">{esc(x)}</div></div>'
        for t, x in steps) + '</div>', unsafe_allow_html=True)