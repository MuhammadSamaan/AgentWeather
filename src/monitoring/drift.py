"""Drift checks: has the data or the model's accuracy changed since training?"""
import numpy as np
import pandas as pd

from src.modeling.final_models import predict_bundle

MONITORED = ["us_aqi", "pm2_5", "pm10", "temperature_2m", "relative_humidity_2m",
             "wind_speed_10m", "uv_index"]
WINDOW_DAYS = 14          # recent window compared with history
SEASON_DAYS = 20          # +/- days around the same calendar date in earlier years
PSI_ALERT = 0.25          # PSI above this = significant shift
MIN_FLAGGED_FEATURES = 2  # data drift needs at least this many shifted features
MIN_EVAL_ROWS = 24        # need at least one day of unseen labelled data
RMSE_RATIO_LIMIT = 1.3    # recent AQI RMSE vs the reference test RMSE
METRICS_CSV = "reports/metrics_test.csv"


def psi(reference, current, bins=10):
    """Population Stability Index between two samples (0 = identical)."""
    reference, current = reference.dropna(), current.dropna()
    if len(reference) < 50 or len(current) < 20:
        return 0.0
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    ref_share = np.clip(np.histogram(reference, edges)[0] / len(reference), 1e-4, None)
    cur_share = np.clip(np.histogram(current, edges)[0] / len(current), 1e-4, None)
    return float(((cur_share - ref_share) * np.log(cur_share / ref_share)).sum())


def check_data_drift(df):
    """Compare the last WINDOW_DAYS with the same season of earlier years."""
    end = df["time"].max()
    start = end - pd.Timedelta(days=WINDOW_DAYS)
    current, history = df[df["time"] > start], df[df["time"] <= start]

    target_doy = current["time"].dt.dayofyear.median()
    distance = (history["time"].dt.dayofyear - target_doy).abs()
    reference = history[np.minimum(distance, 365 - distance) <= SEASON_DAYS]

    scores = {c: psi(reference[c], current[c]) for c in MONITORED if c in df.columns}
    flagged = [c for c, v in scores.items() if v >= PSI_ALERT]
    return {"psi": {c: round(v, 3) for c, v in scores.items()}, "flagged": flagged,
            "drift": len(flagged) >= MIN_FLAGGED_FEATURES,
            "reference_rows": int(len(reference)), "current_rows": int(len(current))}


def check_performance(df, bundle):
    """Score the bundle on labelled rows that appeared AFTER it was trained."""
    cutoff = pd.Timestamp(bundle["trained_until"])
    new = df[df["time"] > cutoff].dropna(subset=["target_us_aqi"])
    result = {"rows_after_training": int(len(new))}
    if len(new) < MIN_EVAL_ROWS:
        return {**result, "status": "insufficient_data", "drift": False}

    pred = predict_bundle(bundle, new)["target_us_aqi"]
    model_rmse = float(np.sqrt(((pred - new["target_us_aqi"]) ** 2).mean()))
    naive_rmse = float(np.sqrt(((new["us_aqi"] - new["target_us_aqi"]) ** 2).mean()))
    metrics = pd.read_csv(METRICS_CSV).set_index("target")
    reference_rmse = float(metrics.loc["target_us_aqi", "rmse"])
    ratio = model_rmse / reference_rmse
    return {**result, "status": "evaluated", "model_rmse": round(model_rmse, 2),
            "naive_rmse": round(naive_rmse, 2), "reference_rmse": round(reference_rmse, 2),
            "ratio": round(ratio, 2),
            "drift": bool(ratio >= RMSE_RATIO_LIMIT or model_rmse > naive_rmse)}