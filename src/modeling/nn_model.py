"""Multi-output neural network (MLP) forecaster.

One network learns all regression targets together. Targets are expressed as the
CHANGE from the current value (residual learning) and wind direction is learned
as sin/cos components, then converted back to degrees. Several seeds are averaged
for a more stable forecast.
"""

import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.modeling.baseline import NAIVE_SOURCE
from src.modeling.ml_models import DIRECTION_TARGET, LOWER_BOUND, UPPER_BOUND

SEEDS = (0, 1, 2)


def _residual_frame(df, plain, with_direction):
    """Targets as change from the current value (+ sin/cos change for direction)."""
    out = pd.DataFrame(index=df.index)
    for t in plain:
        out[t] = df[t] - df[NAIVE_SOURCE[t]]
    if with_direction:
        rad_t = np.deg2rad(df[DIRECTION_TARGET])
        rad_c = np.deg2rad(df[NAIVE_SOURCE[DIRECTION_TARGET]])
        out["d_sin"] = np.sin(rad_t) - np.sin(rad_c)
        out["d_cos"] = np.cos(rad_t) - np.cos(rad_c)
    return out


def predict_mlp(targets, train, evaluate, features, seeds=SEEDS):
    """Train the MLP on `train`; return {target: predictions for `evaluate`}."""
    plain = [t for t in targets if t != DIRECTION_TARGET]
    with_direction = DIRECTION_TARGET in targets
    y_train = _residual_frame(train, plain, with_direction)
    y_scaler = StandardScaler().fit(y_train)

    outputs = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for seed in seeds:
            model = make_pipeline(
                SimpleImputer(strategy="median"), StandardScaler(),
                MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1.0, learning_rate_init=1e-3,
                             early_stopping=True, validation_fraction=0.15,
                             n_iter_no_change=10, max_iter=200, random_state=seed))
            model.fit(train[features], y_scaler.transform(y_train))
            outputs.append(y_scaler.inverse_transform(model.predict(evaluate[features])))
    delta = pd.DataFrame(np.mean(outputs, axis=0), columns=y_train.columns, index=evaluate.index)

    preds = {}
    for t in plain:
        value = evaluate[NAIVE_SOURCE[t]] + delta[t]
        preds[t] = np.clip(value.to_numpy(), LOWER_BOUND, UPPER_BOUND.get(t))
    if with_direction:
        rad_c = np.deg2rad(evaluate[NAIVE_SOURCE[DIRECTION_TARGET]])
        sin_p = np.sin(rad_c) + delta["d_sin"]
        cos_p = np.cos(rad_c) + delta["d_cos"]
        preds[DIRECTION_TARGET] = (np.rad2deg(np.arctan2(sin_p, cos_p)) % 360).to_numpy()
    return preds