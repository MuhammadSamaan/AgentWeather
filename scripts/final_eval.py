"""Select the best model per metric on validation, then evaluate once on the test window.

Steps:
  1. Train every candidate (naive, ridge, hgb, ridge_res, hgb_res, mlp) on TRAIN,
     score on VALIDATION, and pick the lowest-RMSE model for each target.
  2. Retrain the chosen models on TRAIN + VALIDATION.
  3. Evaluate once on the untouched TEST window and save the results to CSV.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, brier_score_loss, mean_absolute_error,
                             mean_squared_error, precision_recall_curve, r2_score,
                             roc_auc_score)

from src.modeling.baseline import NAIVE_SOURCE
from src.modeling.data import (GAP_HOURS, REGRESSION_TARGETS, TEST_START, feature_columns,
                               load_features, time_split)
from src.modeling.ml_models import (BASE_MODELS, DIRECTION_TARGET, MODEL_NAMES,
                                    predict_rain_probability, predict_regression)
from src.modeling.nn_model import predict_mlp

REPORT_DIR = Path("reports")
RAIN_TARGET = "target_rain"
RAIN_THRESHOLD_MM = 0.1


def circ_error(pred, actual):
    """Smallest signed angle difference in degrees."""
    return (np.asarray(pred) - np.asarray(actual) + 180.0) % 360.0 - 180.0


def score(target, actual, pred):
    """Return (rmse, mae, r2). Wind direction uses circular errors and has no R2."""
    if target == DIRECTION_TARGET:
        err = circ_error(pred, actual)
        return float(np.sqrt((err ** 2).mean())), float(np.abs(err).mean()), np.nan
    return (float(np.sqrt(mean_squared_error(actual, pred))),
            float(mean_absolute_error(actual, pred)), float(r2_score(actual, pred)))


def run_candidates(train, evaluate, features, targets):
    """Return {model_name: {target: predictions}} including the naive baseline."""
    results = {"naive": {t: evaluate[NAIVE_SOURCE[t]].to_numpy() for t in targets}}
    for name in MODEL_NAMES:
        print(f"  training {name} ...")
        results[name] = predict_regression(name, targets, train, evaluate, features)
    print("  training mlp ...")
    results["mlp"] = predict_mlp(targets, train, evaluate, features)
    return results


def best_f1_threshold(actual, prob):
    """Probability threshold that maximises F1 on the given data."""
    precision, recall, thresholds = precision_recall_curve(actual, prob)
    f1 = 2 * precision[:-1] * recall[:-1] / np.clip(precision[:-1] + recall[:-1], 1e-9, None)
    return float(thresholds[int(np.argmax(f1))])


def main():
    df = load_features()
    features = feature_columns(df)
    train, val, test = time_split(df)
    full_train = df[df["time"] < TEST_START - pd.Timedelta(hours=GAP_HOURS)]
    print(f"train {len(train)} | val {len(val)} | train+val {len(full_train)} | test {len(test)}")

    # ---------- 1. model selection on validation ----------
    print("Validation: training all candidates")
    val_preds = run_candidates(train, val, features, REGRESSION_TARGETS)
    chosen, selection_rows = {}, []
    for t in REGRESSION_TARGETS:
        scores = {m: score(t, val[t], p[t]) for m, p in val_preds.items()}
        chosen[t] = min(scores, key=lambda m: (scores[m][0], m != "naive"))
        for m, (rmse, mae, r2) in scores.items():
            selection_rows.append({"target": t, "model": m, "val_rmse": rmse,
                                   "val_mae": mae, "val_r2": r2, "chosen": m == chosen[t]})
    REPORT_DIR.mkdir(exist_ok=True)
    pd.DataFrame(selection_rows).round(4).to_csv(REPORT_DIR / "model_selection_val.csv", index=False)
    print("Chosen per target:", chosen)

    # ---------- 2. retrain chosen models on train+val, 3. one test evaluation ----------
    print("Test: retraining on train+val")
    needed = sorted(set(chosen.values()) - {"naive"})
    test_preds = {"naive": {t: test[NAIVE_SOURCE[t]].to_numpy() for t in REGRESSION_TARGETS}}
    for name in needed:
        print(f"  training {name} on train+val ...")
        if name == "mlp":
            test_preds[name] = predict_mlp(REGRESSION_TARGETS, full_train, test, features)
        else:
            test_preds[name] = predict_regression(name, REGRESSION_TARGETS, full_train, test, features)

    rows = []
    for t in REGRESSION_TARGETS:
        rmse, mae, r2 = score(t, test[t], test_preds[chosen[t]][t])
        n_rmse, n_mae, n_r2 = score(t, test[t], test_preds["naive"][t])
        rows.append({"target": t, "model": chosen[t], "rmse": rmse, "mae": mae, "r2": r2,
                     "naive_rmse": n_rmse, "naive_mae": n_mae, "naive_r2": n_r2,
                     "rmse_gain_pct": (1 - rmse / n_rmse) * 100})
    out = pd.DataFrame(rows).round(3)
    out.to_csv(REPORT_DIR / "metrics_test.csv", index=False)
    print("\nTEST RESULTS (regression)")
    print(out.to_string(index=False))

    # ---------- rain classifier ----------
    print("\nRain: model selection on validation")
    val_prob = {m: predict_rain_probability(m, train, val, features) for m in BASE_MODELS}
    best_rain = max(val_prob, key=lambda m: average_precision_score(val[RAIN_TARGET], val_prob[m]))
    threshold = best_f1_threshold(val[RAIN_TARGET], val_prob[best_rain])
    prob = predict_rain_probability(best_rain, full_train, test, features)
    y = test[RAIN_TARGET].astype(int).to_numpy()
    flag = prob >= threshold
    naive_flag = (test[NAIVE_SOURCE["target_precipitation"]] >= RAIN_THRESHOLD_MM).to_numpy()

    def pr(flag_):
        tp = int((flag_ & (y == 1)).sum())
        return tp / max(int(flag_.sum()), 1), tp / max(int(y.sum()), 1)

    precision, recall = pr(flag)
    n_precision, n_recall = pr(naive_flag)
    rain = pd.DataFrame([{
        "model": best_rain, "threshold": round(threshold, 3), "base_rate": round(y.mean(), 4),
        "pr_auc": average_precision_score(y, prob), "roc_auc": roc_auc_score(y, prob),
        "brier": brier_score_loss(y, prob), "precision": precision, "recall": recall,
        "naive_precision": n_precision, "naive_recall": n_recall}]).round(3)
    rain.to_csv(REPORT_DIR / "rain_test.csv", index=False)
    print("\nTEST RESULTS (rain probability)")
    print(rain.to_string(index=False))
    print("\nSaved: reports/model_selection_val.csv, reports/metrics_test.csv, reports/rain_test.csv")


if __name__ == "__main__":
    main()