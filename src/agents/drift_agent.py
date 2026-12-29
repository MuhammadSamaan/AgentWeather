from src.agents.forecast_tool import load_bundle
from src.agents.state import log_entry
from src.modeling.data import load_features
from src.monitoring.drift import (PSI_ALERT, RMSE_RATIO_LIMIT, check_data_drift,
                                  check_performance)
from src.store.agent_logs import record_drift


def drift_agent(state):
    try:
        df = load_features(refresh=True)
        data = check_data_drift(df)
        perf = check_performance(df, load_bundle())
    except Exception as exc:
        return {"drift": None,
                "log": [log_entry("drift", f"Drift check failed: {type(exc).__name__}: {exc}", "error")]}

    retrain = data["drift"] or perf["drift"]
    action = "retrain_requested" if retrain else "none"
    for feature, score in data["psi"].items():
        record_drift(feature, "data", score, PSI_ALERT, feature in data["flagged"], action)
    if perf["status"] == "evaluated":
        record_drift("us_aqi", "model", perf["ratio"], RMSE_RATIO_LIMIT, perf["drift"], action)

    logs = [log_entry("drift", f"Data drift: {'YES' if data['drift'] else 'no'} "
                               f"(shifted features: {data['flagged'] or 'none'})")]
    if perf["status"] == "insufficient_data":
        logs.append(log_entry("drift", f"Performance check skipped: only {perf['rows_after_training']} "
                                       f"labelled rows after training"))
    else:
        logs.append(log_entry("drift", f"AQI RMSE {perf['model_rmse']} vs reference {perf['reference_rmse']} "
                                       f"(ratio {perf['ratio']}, naive {perf['naive_rmse']}): "
                                       f"{'DRIFT' if perf['drift'] else 'ok'}"))
    logs.append(log_entry("drift", "Retraining recommended" if retrain else "No retraining needed",
                          "warning" if retrain else "info"))
    return {"drift": {"retrain": retrain, "data": data, "performance": perf}, "log": logs}