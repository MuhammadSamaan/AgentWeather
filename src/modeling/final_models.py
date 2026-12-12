"""Fit, save and use the final deployment models (one bundle for all targets).

The model chosen per target comes from reports/model_selection_val.csv (validation
only); the rain model and threshold come from reports/rain_test.csv. The bundle is
trained on ALL labelled rows, because evaluation is already finished.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from src.modeling.baseline import NAIVE_SOURCE
from src.modeling.ml_models import (DIRECTION_TARGET, LOWER_BOUND, UPPER_BOUND,
                                    make_classifier, make_regressor)

SELECTION_CSV = Path("reports/model_selection_val.csv")
RAIN_CSV = Path("reports/rain_test.csv")
RAIN_TARGET = "target_rain"


def _split_name(name):
    """'hgb_res' -> ('hgb', True); 'ridge' -> ('ridge', False)."""
    return (name[:-4], True) if name.endswith("_res") else (name, False)


def fit_bundle(df, features):
    """Train the chosen model for every target plus the rain classifier."""
    selection = pd.read_csv(SELECTION_CSV)
    chosen = selection[selection["chosen"]].set_index("target")["model"].to_dict()
    bundle = {"features": features, "targets": {},
              "trained_until": str(df["time"].max())}

    for target, name in chosen.items():
        if name == "naive":
            bundle["targets"][target] = {"kind": "naive"}
            continue
        if name == "mlp":
            raise ValueError("MLP is not supported in the bundle (it was never selected).")
        base, residual = _split_name(name)
        source = NAIVE_SOURCE[target]
        x = df[features]
        if target == DIRECTION_TARGET:
            models = []
            for fn in (np.sin, np.cos):
                y = fn(np.deg2rad(df[target]))
                if residual:
                    y = y - fn(np.deg2rad(df[source]))
                models.append(make_regressor(base).fit(x, y))
        else:
            y = df[target] - df[source] if residual else df[target]
            models = [make_regressor(base).fit(x, y)]
        bundle["targets"][target] = {"kind": "model", "name": name,
                                     "residual": residual, "models": models}
        print(f"  fitted {target}: {name}")

    rain_row = pd.read_csv(RAIN_CSV).iloc[0]
    rain_model = make_classifier(rain_row["model"]).fit(df[features], df[RAIN_TARGET].astype(int))
    bundle["rain"] = {"model": rain_model, "name": rain_row["model"],
                      "threshold": float(rain_row["threshold"])}
    print(f"  fitted rain classifier: {rain_row['model']} (threshold {rain_row['threshold']})")
    return bundle


def predict_bundle(bundle, rows):
    """Return a DataFrame of 24 h ahead forecasts for the given feature rows."""
    x = rows[bundle["features"]]
    out = pd.DataFrame(index=rows.index)
    for target, spec in bundle["targets"].items():
        source = NAIVE_SOURCE[target]
        if spec["kind"] == "naive":
            out[target] = rows[source]
        elif target == DIRECTION_TARGET:
            parts = []
            for fn, model in zip((np.sin, np.cos), spec["models"]):
                pred = model.predict(x)
                if spec["residual"]:
                    pred = pred + fn(np.deg2rad(rows[source]))
                parts.append(pred)
            out[target] = np.rad2deg(np.arctan2(parts[0], parts[1])) % 360
        else:
            pred = spec["models"][0].predict(x)
            if spec["residual"]:
                pred = pred + rows[source].to_numpy()
            out[target] = np.clip(pred, LOWER_BOUND, UPPER_BOUND.get(target))
    out["rain_probability"] = bundle["rain"]["model"].predict_proba(x)[:, 1]
    out["rain_expected"] = out["rain_probability"] >= bundle["rain"]["threshold"]
    return out