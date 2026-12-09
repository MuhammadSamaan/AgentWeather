"""Train Ridge and HistGradientBoosting models and compare them with the naive baseline.

Models are trained on the TRAIN split and judged on the VALIDATION split.
The TEST split is kept untouched for the final evaluation.
Run from the project root:  python -m scripts.train_ml
"""

import time

import pandas as pd

from src.modeling.baseline import NAIVE_SOURCE, rain_report
from src.modeling.data import (CLASSIFICATION_TARGET, REGRESSION_TARGETS, feature_columns,
                               load_features, time_split)
from src.modeling.metrics import (best_f1_threshold, classification_metrics,
                                  regression_metrics)

from src.modeling.ml_models import (BASE_MODELS, DIRECTION_TARGET, MODEL_NAMES,
                                    predict_rain_probability, predict_regression)


def main():
    df = load_features()
    train, val, _ = time_split(df)
    features = feature_columns(df)
    print(f"Train rows: {len(train)} | validation rows: {len(val)} | features: {len(features)}\n")

    # metrics[model][target] -> dict of RMSE / MAE / R2
    metrics = {"naive": {}}
    for target, source in NAIVE_SOURCE.items():
        metrics["naive"][target] = regression_metrics(
            val[target], val[source], circular=(target == DIRECTION_TARGET))

    for name in MODEL_NAMES:
        start = time.time()
        preds = predict_regression(name, REGRESSION_TARGETS, train, val, features)
        metrics[name] = {t: regression_metrics(val[t], p, circular=(t == DIRECTION_TARGET))
                         for t, p in preds.items()}
        print(f"Trained {name} on {len(REGRESSION_TARGETS)} targets in {time.time() - start:.0f}s")

    labels = [t.replace("target_", "") for t in REGRESSION_TARGETS]
    models = ["naive"] + MODEL_NAMES
    for metric in ("RMSE", "MAE", "R2"):
        table = pd.DataFrame({m: [metrics[m][t][metric] for t in REGRESSION_TARGETS]
                              for m in models}, index=labels)
        print(f"\n{metric} on validation:")
        print(table.round(3).to_string())

    skill = pd.DataFrame({m: [100 * (1 - metrics[m][t]["RMSE"] / metrics["naive"][t]["RMSE"])
                              for t in REGRESSION_TARGETS] for m in MODEL_NAMES}, index=labels)
    print("\nRMSE improvement over naive baseline, % (positive = better than naive):")
    print(skill.round(1).to_string())

    # Rain classification
    y_val = val[CLASSIFICATION_TARGET].astype(int).to_numpy()
    print(f"\nRain on validation (base rate {y_val.mean():.2%}) - naive: {rain_report(val)}")
    rows = {}
    for name in BASE_MODELS:
        prob = predict_rain_probability(name, train, val, features)
        rows[name] = classification_metrics(y_val, prob, best_f1_threshold(y_val, prob))
    print(pd.DataFrame(rows).T.round(3).to_string())


if __name__ == "__main__":
    main()