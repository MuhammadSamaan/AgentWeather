"""Time every step the dashboard performs, to find what is slow."""
import time

from src.agents.alert_agent import alert_agent
from src.agents.forecast_tool import get_latest_forecast, load_bundle, load_recent_raw
from src.agents.report_agent import report_agent


def step(name, func):
    start = time.time()
    result = func()
    print(f"{name}: {time.time() - start:.1f}s", flush=True)
    return result


bundle = step("load_bundle", load_bundle)
raw = step("load_recent_raw", load_recent_raw)
forecast = step("get_latest_forecast", lambda: get_latest_forecast(bundle, raw))
alerts = step("alert_agent", lambda: alert_agent({"forecast": forecast}))
report = step("report_agent", lambda: report_agent({"forecast": forecast, "alerts": alerts["alerts"]}))
print("report source:", report["report_source"])