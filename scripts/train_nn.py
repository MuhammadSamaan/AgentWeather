"""Train a multi-output MLP (residual targets, circular wind direction) and compare with naive.

Evaluation is on the VALIDATION window only (the test window stays untouched).
"""
import time

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CACHE_PATH = "data/weather_features.parquet"
VAL_START = pd.Timestamp("2025-07-01")
TEST_START = pd.Timestamp("2026-01-01")
GAP = pd.Timedelta(hours=24)
SEEDS = (0, 1, 2)
DIR = "wind_direction_10m"


def circ_diff(a, b):
    """Smallest signed angle difference in degrees."""
    return (a - b + 180.0) % 360.0 - 180.0


def residual_targets(df, plain):
    """Return a frame of targets expressed as change from the current value."""
    out = pd.DataFrame(index=df.index)
    for t in plain:
        out[t] = df[t] - df[t.replace("target_", "")]
    rad_t = np.deg2rad(df[f"target_{DIR}"])
    rad_c = np.deg2rad(df[DIR])
    out["d_sin"] = np.sin(rad_t) - np.sin(rad_c)
    out["d_cos"] = np.cos(rad_t) - np.cos(rad_c)
    return out


def main() -> None:
    df = pd.read_parquet(CACHE_PATH)
    df["time"] = pd.to_datetime(df["time"]).dt.tz_localize(None)
    df = df.sort_values("time").reset_index(drop=True)

    plain = [c for c in df.columns if c.startswith("target_")
             and c not in ("target_rain", f"target_{DIR}")]
    features = [c for c in df.columns
                if not c.startswith("target_") and c not in ("city", "time", "id")
                and pd.api.types.is_numeric_dtype(df[c])]

    train = df[df["time"] < VAL_START - GAP]
    val = df[(df["time"] >= VAL_START) & (df["time"] < TEST_START - GAP)]
    print(f"Features: {len(features)} | train rows: {len(train)} | validation rows: {len(val)}")

    y_train = residual_targets(train, plain)
    y_scaler = StandardScaler().fit(y_train)

    preds = []
    start = time.time()
    for seed in SEEDS:
        model = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1.0, learning_rate_init=1e-3,
                         early_stopping=True, validation_fraction=0.15,
                         n_iter_no_change=10, max_iter=200, random_state=seed),
        )
        model.fit(train[features], y_scaler.transform(y_train))
        preds.append(y_scaler.inverse_transform(model.predict(val[features])))
    print(f"{len(SEEDS)} MLPs trained in {time.time() - start:.0f}s")
    pred = pd.DataFrame(np.mean(preds, axis=0), columns=y_train.columns, index=val.index)

    rows = []
    for t in plain:
        cur = val[t.replace("target_", "")]
        p = cur + pred[t]  # add the predicted change back to the current value
        y = val[t]
        rows.append({"target": t,
                     "mlp_rmse": np.sqrt(mean_squared_error(y, p)),
                     "mlp_mae": mean_absolute_error(y, p),
                     "mlp_r2": r2_score(y, p),
                     "naive_rmse": np.sqrt(mean_squared_error(y, cur))})

    # Wind direction: rebuild sin/cos, convert back with atan2, compare circularly.
    cur_rad = np.deg2rad(val[DIR])
    sin_p = np.sin(cur_rad) + pred["d_sin"]
    cos_p = np.cos(cur_rad) + pred["d_cos"]
    ang = np.rad2deg(np.arctan2(sin_p, cos_p)) % 360.0
    err = circ_diff(ang, val[f"target_{DIR}"])
    nerr = circ_diff(val[DIR], val[f"target_{DIR}"])
    rows.append({"target": f"target_{DIR}",
                 "mlp_rmse": np.sqrt((err ** 2).mean()), "mlp_mae": err.abs().mean(),
                 "mlp_r2": np.nan, "naive_rmse": np.sqrt((nerr ** 2).mean())})

    out = pd.DataFrame(rows)
    out["rmse_gain_%"] = (1 - out["mlp_rmse"] / out["naive_rmse"]) * 100
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()