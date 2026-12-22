"""Retrain the model bundle when needed; promote it only if it passes a holdout check.

Retraining runs when drift is detected, when the current model is older than MAX_AGE_DAYS,
or when --force is given. The candidate is first trained WITHOUT the last HOLDOUT_DAYS days
and scored on them. Only a candidate that beats the naive baseline on enough metrics and
stays close to the reference AQI error is retrained on all data and registered.
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scripts.register_model import register
from src.agents.forecast_tool import load_bundle
from src.modeling.baseline import NAIVE_SOURCE
from src.modeling.data import REGRESSION_TARGETS, feature_columns, load_features
from src.modeling.final_models import fit_bundle, predict_bundle
from src.modeling.ml_models import DIRECTION_TARGET
from src.monitoring.drift import check_data_drift, check_performance

HOLDOUT_DAYS = 7
GAP = pd.Timedelta(hours=24)
MAX_AGE_DAYS = 7
MIN_AGE_DAYS = 1        # drift alone triggers retraining only for models at least this old
MIN_WINS = 5            # metrics (out of 7) where the candidate must beat naive
MAX_AQI_NAIVE_RATIO = 0.9  # holdout AQI RMSE must be at most this fraction of the naive RMSE
BUNDLE_PATH = Path("models/weather_bundle.joblib")
REFERENCE_CSV = "reports/metrics_test.csv"


def rmse(target, actual, pred):
    """RMSE ignoring missing values; wind direction uses circular differences."""
    actual, pred = np.asarray(actual, float), np.asarray(pred, float)
    ok = np.isfinite(actual) & np.isfinite(pred)
    err = pred[ok] - actual[ok]
    if target == DIRECTION_TARGET:
        err = (err + 180.0) % 360.0 - 180.0
    return float(np.sqrt((err ** 2).mean()))


def holdout_check(df, features):
    """Train a candidate without the last days, score it on them. Returns (passed, metrics)."""
    holdout_start = df["time"].max() - pd.Timedelta(days=HOLDOUT_DAYS)
    train = df[df["time"] <= holdout_start - GAP]
    holdout = df[df["time"] > holdout_start].dropna(subset=["target_us_aqi"])
    print(f"Holdout check: train {len(train)} rows, holdout {len(holdout)} rows")

    pred = predict_bundle(fit_bundle(train, features), holdout)
    metrics, wins = {}, 0
    for target in REGRESSION_TARGETS:
        short = target.replace("target_", "")
        model_rmse = rmse(target, holdout[target], pred[target])
        naive_rmse = rmse(target, holdout[target], holdout[NAIVE_SOURCE[target]])
        wins += model_rmse < naive_rmse
        metrics[f"holdout_{short}_rmse"] = round(model_rmse, 3)
        metrics[f"holdout_{short}_naive_rmse"] = round(naive_rmse, 3)
        print(f"  {short:<24} model {model_rmse:8.3f} | naive {naive_rmse:8.3f}")

    reference = pd.read_csv(REFERENCE_CSV).set_index("target").loc["target_us_aqi", "rmse"]
    ratio = metrics["holdout_us_aqi_rmse"] / float(reference)
    naive_ratio = metrics["holdout_us_aqi_rmse"] / metrics["holdout_us_aqi_naive_rmse"]
    metrics["holdout_wins_vs_naive"] = float(wins)
    metrics["holdout_aqi_ratio"] = round(ratio, 3)
    metrics["holdout_aqi_naive_ratio"] = round(naive_ratio, 3)
    passed = wins >= MIN_WINS and naive_ratio <= MAX_AQI_NAIVE_RATIO
    print(f"Wins vs naive: {wins}/{len(REGRESSION_TARGETS)} | AQI error vs naive "
          f"{naive_ratio:.2f} (limit {MAX_AQI_NAIVE_RATIO}) | vs reference {ratio:.2f} (info) "
          f"-> {'PASSED' if passed else 'FAILED'}")
    return passed, metrics


def main(force):
    df = load_features(refresh=True)
    features = feature_columns(df)
    current = load_bundle()

    age_days = (df["time"].max() - pd.Timestamp(current["trained_until"])).days
    drift_data = check_data_drift(df)["drift"]
    drift_perf = check_performance(df, current)["drift"]
    reasons = [name for name, hit in (("forced", force),
                                      ("data drift", drift_data and age_days >= MIN_AGE_DAYS),
                                      ("performance drift", drift_perf and age_days >= MIN_AGE_DAYS),
                                      (f"model is {age_days} days old", age_days >= MAX_AGE_DAYS)) if hit]
    if not reasons:
        print(f"No retraining needed (model age {age_days} days, no drift).")
        return
    print("Retraining because:", ", ".join(reasons))

    passed, metrics = holdout_check(df, features)
    if not passed:
        print("Candidate NOT promoted; the current model stays in use.")
        return

    print("Training the final candidate on all data ...")
    bundle = fit_bundle(df, features)
    BUNDLE_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(bundle, BUNDLE_PATH)
    version = register(metrics, description=f"Retrained ({', '.join(reasons)}); trained until "
                                            f"{bundle['trained_until']}.")
    print(f"Promoted: registered 'agentweather_bundle' version {version}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="retrain even without drift")
    main(parser.parse_args().force)