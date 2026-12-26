"""AgentWeather dashboard: 24 h ahead weather and air-quality forecast for Karachi."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make `src` importable

import pandas as pd
import streamlit as st
import altair as alt

try:  # on Streamlit Cloud the keys come from st.secrets; locally from .env
    for _key in ("HOPSWORKS_API_KEY", "HOPSWORKS_PROJECT", "HOPSWORKS_HOST", "GROQ_API_KEY"):
        if _key in st.secrets:
            os.environ[_key] = str(st.secrets[_key])
except Exception:
    pass

from src.agents.alert_agent import alert_agent
from src.agents.drift_agent import drift_agent
from src.agents.forecast_tool import (get_latest_forecast, load_bundle, load_model_info, load_recent_raw)
from src.agents.report_agent import compass, report_agent
from src.config import PRETTY_NAMES
from src.labels import METRIC_COLUMNS, MODEL_NAMES

LOCAL_TZ = "Asia/Karachi"
st.set_page_config(page_title="AgentWeather Karachi", page_icon="🌤️", layout="wide")

st.markdown(
    "<style>@media (max-width: 640px) { h1 { font-size: 1.8rem !important; } }</style>",
    unsafe_allow_html=True)


def compass_short(deg):
    """Short compass label (N, NE, ...) so the metric card never gets cut off."""
    return ["N", "NE", "E", "SE", "S", "SW", "W", "NW"][int((deg + 22.5) // 45) % 8]


def signed(value, digits):
    """Format a signed delta; adding 0.0 turns -0.0 into 0.0."""
    value = round(value, digits) + 0.0
    return f"{value:+.{digits}f}"


def aqi_label(value):
    for limit, label in [(50, "Good"), (100, "Moderate"), (150, "Unhealthy for Sensitive Groups"),
                         (200, "Unhealthy"), (300, "Very Unhealthy")]:
        if value <= limit:
            return label
    return "Hazardous"


def aqi_color(value):
    """Standard US AQI colour for a value."""
    for limit, color in [(50, "#2ECC71"), (100, "#D4AC0D"), (150, "#E67E22"),
                         (200, "#E74C3C"), (300, "#8E44AD")]:
        if value <= limit:
            return color
    return "#7E0023"


@st.cache_resource(ttl=6 * 3600)
def get_bundle():
    return load_bundle()


@st.cache_data(ttl=1800, show_spinner="Loading the latest weather data ...")
def get_raw():
    return load_recent_raw()


@st.cache_data(ttl=1800, show_spinner="Running the forecast, alert and report agents ...")
def get_package():
    bundle, raw = get_bundle(), get_raw()
    forecast = get_latest_forecast(bundle, raw)
    alerts = alert_agent({"forecast": forecast})
    report = report_agent({"forecast": forecast, "alerts": alerts["alerts"]})
    return {"forecast": forecast, "alerts": alerts["alerts"], "report": report["report"],
            "report_source": report["report_source"], "log": alerts["log"] + report["log"],
            "trained_until": bundle["trained_until"]}


@st.cache_data(ttl=3600)
def get_model_info():
    """Registry info for the status tab; None if the registry is unreachable."""
    try:
        return load_model_info()
    except Exception:
        return None


@st.cache_data(ttl=1800)
def get_log_summary():
    """Number of stored forecasts and the first/last issue time; None if unavailable."""
    try:
        from src.store.forecast_log import read_log
        log = read_log()
        if log.empty:
            return {"count": 0}
        return {"count": len(log), "first": log["issued_from"].min(),
                "last": log["issued_from"].max()}
    except Exception:
        return None

@st.cache_data(ttl=1800)
def get_pairs():
    """Logged forecasts joined with actual observations; None if unavailable."""
    try:
        from src.store.forecast_log import compare_with_actuals, read_log
        return compare_with_actuals(read_log(), get_raw())
    except Exception:
        return None

LABEL = "#9CA3AF"  # neutral grey, readable on both light and dark themes


def centered(text, size="1.05rem", weight=600, opacity=1.0):
    """Centered text line that follows the app theme (light or dark)."""
    st.markdown(f"<div style='text-align:center;font-size:{size};font-weight:{weight};"
                f"opacity:{opacity};margin:0.35rem 0'>{text}</div>", unsafe_allow_html=True)


LOCAL_TZ = "Asia/Karachi"


def line_chart(frame):
    """Line chart whose y-axis fits the data instead of always starting at zero."""
    long = frame.reset_index().melt(frame.index.name or "index", var_name="series", value_name="value")
    time_col = long.columns[0]
    many = frame.shape[1] > 1
    chart = alt.Chart(long).mark_line().encode(
        x=alt.X(f"{time_col}:T", title=None,
                axis=alt.Axis(format="%d %b", labelAngle=0, tickCount=7)),
        y=alt.Y("value:Q", title=None, scale=alt.Scale(zero=False)),
        color=alt.Color("series:N", scale=alt.Scale(range=["#0EA5E9", "#F97316"]),
                        legend=alt.Legend(orient="bottom", title=None) if many else None))
    return chart.properties(height=260)


def pretty_log(rows):
    """Turn raw agent log rows into a readable table (Karachi time)."""
    log = pd.DataFrame(rows)
    log["time"] = (pd.to_datetime(log["time"], utc=True)
                   .dt.tz_convert(LOCAL_TZ).dt.strftime("%d %b, %H:%M:%S"))
    log["agent"] = log["agent"].str.capitalize()
    log["level"] = log["level"].str.capitalize()
    return log[["time", "agent", "level", "message"]].rename(columns={
        "time": "Time (Karachi)", "agent": "Agent", "level": "Level", "message": "Message"})
        
        
def importance_chart(series):
    """Horizontal bars of average SHAP effect, largest on top."""
    data = pd.DataFrame({"feature": series.index, "value": series.values})
    base = alt.Chart(data).encode(
        y=alt.Y("feature:N", sort=None, title=None,
                axis=alt.Axis(labelLimit=400, labelFontSize=12)),
        x=alt.X("value:Q", title="Average effect on predicted AQI", axis=alt.Axis(grid=False),
                scale=alt.Scale(domain=[0, series.max() * 1.15])))
    bars = base.mark_bar(color="#0EA5E9")
    labels = base.mark_text(align="left", dx=4, fontSize=12, color=LABEL).encode(
        text=alt.Text("value:Q", format=".1f"))
    return (bars + labels).properties(height=30 * len(series) + 40)


def lime_chart(table):
    """Green bars push the forecast up, red bars push it down."""
    low = min(table["weight"].min(), 0)
    span = table["weight"].max() - low
    base = alt.Chart(table).encode(
        y=alt.Y("rule:N", sort=None, title=None,
                axis=alt.Axis(labelLimit=400, labelFontSize=12)),
        x=alt.X("weight:Q", title="Effect on predicted AQI", axis=alt.Axis(grid=False),
                scale=alt.Scale(domain=[low - 0.12 * span, table["weight"].max() + 0.12 * span])))
    bars = base.mark_bar().encode(color=alt.condition(
        alt.datum.weight > 0, alt.value("#22C55E"), alt.value("#EF4444")))
    up = base.mark_text(align="left", dx=4, fontSize=12, color=LABEL).encode(
        text=alt.Text("weight:Q", format="+.1f")).transform_filter(alt.datum.weight > 0)
    down = base.mark_text(align="right", dx=-4, fontSize=12, color=LABEL).encode(
        text=alt.Text("weight:Q", format="+.1f")).transform_filter(alt.datum.weight <= 0)
    return (bars + up + down).properties(height=34 * len(table) + 40)


st.title("🌤️ AgentWeather: Karachi 24-hour forecast")
if st.button("Refresh data"):
    st.cache_data.clear()
    st.rerun()

package = get_package()
fc, f = package["forecast"], package["forecast"]["forecast"]
st.caption(f"Latest data hour: {fc['issued_from_local'][:16]} (Karachi time) | "
           f"Forecast for: {fc['forecast_for_local'][:16]} | "
           f"Model trained until: {package['trained_until'][:16]} UTC")

for alert in package["alerts"]:
    {"critical": st.error, "warning": st.warning}.get(alert["severity"], st.info)(alert["message"])
if not package["alerts"]:
    st.success("No alerts: conditions are expected to be normal.")

# row1 = st.columns(4)
# row1[0].metric("Air quality (US AQI)", f"{f['aqi']:.0f}", f"{f['aqi'] - fc['current']['aqi']:+.0f} vs now",
#                delta_color="inverse")
row1 = st.columns(4)
row1[0].metric("Air quality (US AQI)", f"{f['aqi']:.0f}",
               f"{signed(f['aqi'] - fc['current']['aqi'], 0)} vs now",
               delta_color="inverse")

row1[0].markdown(
    f"<span style='background:{aqi_color(f['aqi'])};color:#fff;padding:2px 10px;"
    f"border-radius:12px;font-size:0.85rem'>{aqi_label(f['aqi'])}</span>",
    unsafe_allow_html=True)

# row1[1].metric("Temperature", f"{f['temperature_c']:.1f} °C",
#                f"{f['temperature_c'] - fc['current']['temperature_c']:+.1f} vs now",
#                delta_color="off")

row1[1].metric("Temperature", f"{f['temperature_c']:.1f} °C",
               f"{signed(f['temperature_c'] - fc['current']['temperature_c'], 1)} vs now",
               delta_color="off")
row1[2].metric("Humidity", f"{f['humidity_pct']:.0f} %")
row1[3].metric("UV index", f"{f['uv_index']:.1f}")
row2 = st.columns(4)
row2[0].metric("Wind speed", f"{f['wind_speed_kmh']:.1f} km/h")
# row2[1].metric("Wind from", f"{compass(f['wind_direction_deg'])} ({f['wind_direction_deg']:.0f}°)")
row2[1].metric("Wind from", f"{compass_short(f['wind_direction_deg'])} ({f['wind_direction_deg']:.0f}°)")
row2[2].metric("Chance of rain", f"{fc['rain_probability']:.0%}")
row2[3].metric("Expected rain", f"{f['precipitation_mm']:.1f} mm")

st.subheader("Weather report")
st.write(package["report"])
st.caption(f"Written by: {package['report_source']}")

tab_history, tab_quality, tab_explain, tab_agents, tab_check, tab_status = st.tabs(
    ["Last 7 days", "Model quality", "Explainability", "Agents and drift",
     "Forecast vs actual", "Model status"])

with tab_history:
    raw = get_raw().copy()
    raw["time"] = raw["time"].dt.tz_convert(LOCAL_TZ).dt.tz_localize(None)
    recent = raw[raw["time"] >= raw["time"].max() - pd.Timedelta(days=7)].set_index("time")
    for title, columns in [("US AQI and PM2.5", ["us_aqi", "pm2_5"]),
                           ("Temperature (°C)", ["temperature_2m"]),
                           ("Humidity (%)", ["relative_humidity_2m"]),
                           ("Wind speed (km/h)", ["wind_speed_10m"])]:
        st.markdown(f"**{title}**")
        st.altair_chart(line_chart(recent[columns].rename(columns=PRETTY_NAMES)), width="stretch")

with tab_quality:
    st.write("Test results on 2026 data the model never saw during training, compared with the "
             "naive baseline (\"same value as 24 hours ago\").")
    metrics = pd.read_csv("reports/metrics_test.csv")
    table = metrics[["target", "model", "rmse", "naive_rmse", "rmse_gain_pct", "mae", "r2"]].copy()
    table["target"] = table["target"].str.replace("target_", "", regex=False).map(PRETTY_NAMES)
    table["model"] = table["model"].map(MODEL_NAMES).fillna(table["model"])
    table = table.rename(columns=METRIC_COLUMNS).round(2)
    number_cols = ["RMSE", "Naive RMSE", "Better than naive (%)", "MAE", "R²"]
    st.dataframe(table, hide_index=True, column_config={
        c: st.column_config.NumberColumn(c, format="%.2f") for c in number_cols})
    st.caption("R² is not reported for wind direction because it is a circular angle. "
               "Rainfall in mm has no real skill (R² below zero), so the rain yes/no model "
               "below is the useful one for rain.")

    st.write("Rain (yes/no) on the same test window:")
    rain = pd.read_csv("reports/rain_test.csv")
    rain["model"] = rain["model"].replace({"ridge": "Logistic regression"})
    rain = rain.rename(columns={
        "model": "Model", "threshold": "Decision threshold", "base_rate": "How often it rains",
        "pr_auc": "PR-AUC", "roc_auc": "ROC-AUC", "brier": "Brier score",
        "precision": "Precision", "recall": "Recall",
        "naive_precision": "Naive precision", "naive_recall": "Naive recall"})
    st.dataframe(rain, hide_index=True, column_config={
        c: st.column_config.NumberColumn(c, format="%.3f") for c in rain.columns if c != "Model"})

with tab_explain:
    centered("What drives the AQI forecast", "1.4rem", 700)
    centered("Left: which inputs matter most overall. Right: why the latest forecast "
             "came out as it did.", "0.9rem", 400, 0.7)
    left, right = st.columns(2, gap="large")
    with left:
        centered("Overall importance (SHAP)")
        shap_top = pd.read_csv("reports/explain/shap_aqi_top20.csv", index_col=0)["mean_abs_shap"].head(12)
        st.altair_chart(importance_chart(shap_top), width="stretch")
        centered("Average effect of each input on the AQI forecast, tested on 2026 data.",
                 "0.85rem", 400, 0.65)
    with right:
        lime = pd.read_csv("reports/explain/lime_aqi_latest.csv")
        centered("This forecast explained (LIME)")
        st.altair_chart(lime_chart(lime), width="stretch")
        centered(f"Forecast made from data up to {lime['row_time'].iloc[0]} UTC. "
                 "Green pushes AQI up, red pushes it down.", "0.85rem", 400, 0.65)

with tab_agents:
    st.markdown("**Agent log**")
    st.dataframe(pretty_log(package["log"]), hide_index=True)
    st.markdown("**Drift agent**")
    if st.button("Run drift check (about a minute)"):
        with st.spinner("Comparing recent data and accuracy with the training period ..."):
            result = drift_agent({})
        st.write("Retraining recommended:", (result.get("drift") or {}).get("retrain"))
        st.json((result.get("drift") or {}).get("data", {}).get("psi", {}))
        st.dataframe(pretty_log(result["log"]), hide_index=True)

with tab_status:
    info = get_model_info()
    trained = pd.to_datetime(package["trained_until"], utc=True)
    age_days = (pd.Timestamp.now(tz="UTC") - trained).days

    cols = st.columns(4)
    cols[0].metric("Model version", f"v{info['version']}" if info else "n/a")
    cols[1].metric("Trained on data until", trained.strftime("%d %b %Y"))
    cols[2].metric("Age of training data", f"{age_days} day{'s' if age_days != 1 else ''}")
    cols[3].metric("Versions in registry", info["n_versions"] if info else "n/a")
    if info and info["registered"]:
        st.caption(f"Latest version registered at: {info['registered'][:19]} UTC")

    st.markdown("**Forecast log**")
    summary = get_log_summary()
    if summary is None:
        st.info("Forecast log is not reachable right now.")
    elif summary["count"] == 0:
        st.info("No forecasts logged yet.")
    else:
        st.write(f"{summary['count']} forecasts stored "
                 f"(from {summary['first']:%d %b %H:%M} to {summary['last']:%d %b %H:%M} UTC). "
                 "They are compared with real observations once the forecast time has passed.")

    st.markdown("**Automation**")
    st.markdown(
        "- **Hourly:** fetch new data, update the feature store, log the 24 h forecast.\n"
        "- **Daily check:** the drift agent compares recent data with the training period "
        "and the model's accuracy with its test score.\n"
        "- **Retraining triggers:** drift detected, or the model is 7 days old.\n"
        "- **Safety gate:** a new model is trained without the last 7 days and must beat the "
        "naive baseline on those days before it replaces the current one.")

with tab_check:
    pairs = get_pairs()
    if pairs is None or pairs.empty:
        st.info("No logged forecast has reached its target hour yet. Check back in a few hours.")
    else:
        st.write(f"{len(pairs)} logged forecasts compared with what actually happened "
                 "(naive = the value observed 24 hours earlier).")
        mae_model = (pairs["aqi_pred"] - pairs["aqi_actual"]).abs().mean()
        mae_naive = (pairs["aqi_naive"] - pairs["aqi_actual"]).abs().mean()
        cols = st.columns(3)
        cols[0].metric("Forecasts compared", len(pairs))
        cols[1].metric("AQI error, model (MAE)", f"{mae_model:.1f}")
        cols[2].metric("AQI error, naive (MAE)", f"{mae_naive:.1f}")

        view = pairs.copy()
        view["time"] = view["forecast_for"].dt.tz_convert(LOCAL_TZ).dt.tz_localize(None)
        view = view.set_index("time")
        for title, name in [("US AQI", "aqi"), ("Temperature (°C)", "temperature_c")]:
            st.markdown(f"**{title}: forecast vs actual**")
            st.altair_chart(line_chart(view[[f"{name}_pred", f"{name}_actual"]].rename(columns={f"{name}_pred": "Forecast", f"{name}_actual": "Actual"})), width="stretch")