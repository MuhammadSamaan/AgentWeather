import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd
import streamlit as st

try:
    for _key in ("HOPSWORKS_API_KEY", "HOPSWORKS_PROJECT", "HOPSWORKS_HOST", "GROQ_API_KEY"):
        if _key in st.secrets:
            os.environ[_key] = str(st.secrets[_key])
except Exception:
    pass

from src.agents.alert_agent import alert_agent
from src.agents.drift_agent import drift_agent
from src.agents.forecast_tool import (get_latest_forecast, load_bundle, load_model_info, load_recent_raw)
from src.agents.report_agent import report_agent
from src.store.agent_logs import CALL_LOG, DRIFT_LOG, FAILURE_LOG, read_table
from theme import css, set_theme
from ui_parts import (AUDIENCES, freshness, render_agents, render_alerts_page, render_check, render_eda,
                      render_explain, render_overview, render_quality, render_recent, render_status)

st.set_page_config(page_title="AgentWeather Karachi", page_icon="🌤️", layout="wide",
                   initial_sidebar_state="auto")

PAGES = ["Overview", "Last 7 days", "Alerts and report", "Data exploration", "Model quality",
         "Explainability", "Forecast vs actual", "Agents and drift", "Model status"]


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
    try:
        return load_model_info()
    except Exception:
        return None


@st.cache_data(ttl=1800)
def get_log_summary():
    try:
        from src.store.forecast_log import read_log
        log = read_log()
        if log.empty:
            return {"count": 0}
        return {"count": len(log), "first": log["issued_from"].min(), "last": log["issued_from"].max()}
    except Exception:
        return None


@st.cache_data(ttl=1800)
def get_pairs():
    try:
        from src.store.forecast_log import compare_with_actuals, read_log
        return compare_with_actuals(read_log(), get_raw())
    except Exception:
        return None


@st.cache_data(ttl=900)
def get_agent_table(name):
    return read_table(name)


def sidebar(package):
    with st.sidebar:
        st.markdown('<div class="aw-brand"><div class="aw-logo">AW</div><div>'
                    '<div class="aw-brand-name">AgentWeather</div>'
                    '<div class="aw-brand-sub">Karachi · 24 h outlook</div></div></div>',
                    unsafe_allow_html=True)
        page = st.radio("Page", PAGES, key="page", label_visibility="collapsed")

        st.markdown('<div class="aw-side-label">View as</div>', unsafe_allow_html=True)
        audience = AUDIENCES[st.radio("Group", list(AUDIENCES), key="group", label_visibility="collapsed")]
        st.markdown('<div class="aw-note">Changes the risk level, alerts and advice.</div>', unsafe_allow_html=True)

        st.markdown('<div class="aw-side-label">Appearance</div>', unsafe_allow_html=True)
        st.radio("Theme", ["Dark", "Light"], key="theme", horizontal=True, label_visibility="collapsed")

        if st.button("Refresh data", width="stretch"):
            st.cache_data.clear()
            st.rerun()

        info = get_model_info()
        issued = pd.Timestamp(package["forecast"]["issued_from_local"][:16])
        dot, fresh = freshness(issued)
        trained = pd.to_datetime(package["trained_until"], utc=True)
        st.markdown(
            '<div class="aw-side-card">'
            f'<span class="aw-dot" style="background:{dot}"></span> <b>{fresh}</b><br>'
            f'Model {"v" + str(info["version"]) if info else "n/a"}, trained until {trained:%d %b %Y}'
            '</div>', unsafe_allow_html=True)
    return page, audience


package = get_package()
if "theme" not in st.session_state:
    st.session_state["theme"] = "Dark"
set_theme(st.session_state["theme"])
st.markdown(f"<style>{css()}</style>", unsafe_allow_html=True)
page, audience = sidebar(package)

raw = get_raw()
if page == "Overview":
    render_overview(package, raw, audience)
elif page == "Last 7 days":
    render_recent(raw)
elif page == "Alerts and report":
    render_alerts_page(package, audience)
elif page == "Data exploration":
    render_eda()
elif page == "Model quality":
    render_quality()
elif page == "Explainability":
    render_explain()
elif page == "Forecast vs actual":
    render_check(get_pairs())
elif page == "Agents and drift":
    render_agents(package, get_agent_table(CALL_LOG), get_agent_table(FAILURE_LOG),
                  get_agent_table(DRIFT_LOG), drift_agent)
else:
    render_status(get_model_info(), package, get_log_summary())

st.markdown('<div class="aw-footer">AgentWeather · Data: Open-Meteo weather and air-quality models. '
            'Forecasts are model estimates, not official weather warnings.</div>', unsafe_allow_html=True)