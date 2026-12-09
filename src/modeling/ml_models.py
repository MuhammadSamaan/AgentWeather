"""Classical machine-learning models for the 24 h ahead forecasts.

Two model families are compared on every target:
  * ridge - regularised linear model (needs imputing + scaling)
  * hgb   - histogram gradient boosting trees (handles missing values natively)
Each family has two variants:
  * plain      - predicts the target value directly
  * "_res"     - predicts the CHANGE from the current value (residual learning),
                 so the model starts from the naive forecast and only learns corrections
Wind direction is an angle, so its sin/cos components are predicted and
converted back to degrees. Rain probability uses a classifier.
"""

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.modeling.baseline import NAIVE_SOURCE

BASE_MODELS = ["ridge", "hgb"]
MODEL_NAMES = BASE_MODELS + [f"{m}_res" for m in BASE_MODELS]
DIRECTION_TARGET = "target_wind_direction_10m"
LOWER_BOUND = 0.0
UPPER_BOUND = {"target_relative_humidity_2m": 100.0}


def make_regressor(name):
    """Create an untrained regressor for a base model name ('ridge' or 'hgb')."""
    if name == "ridge":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=10.0))
    return HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
        min_samples_leaf=40, l2_regularization=1.0, random_state=42)


def make_classifier(name):
    """Create an untrained rain classifier (outputs probabilities)."""
    if name == "ridge":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(C=0.1, max_iter=3000))
    return HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
        min_samples_leaf=40, l2_regularization=1.0, random_state=42)


def _fit_predict(base, x_train, y_train, x_eval, now_train=None, now_eval=None):
    """Fit one regressor. With `now_*` given, learn the change from the current value."""
    model = make_regressor(base)
    if now_train is None:
        model.fit(x_train, y_train)
        return model.predict(x_eval)
    model.fit(x_train, np.asarray(y_train) - np.asarray(now_train))
    return np.asarray(now_eval) + model.predict(x_eval)


def predict_regression(name, targets, train, evaluate, features):
    """Train one model per target on `train`; return {target: predictions for `evaluate`}."""
    residual = name.endswith("_res")
    base = name[:-4] if residual else name
    x_train, x_eval = train[features], evaluate[features]
    preds = {}
    for target in targets:
        source = NAIVE_SOURCE[target]
        if target == DIRECTION_TARGET:
            rad_y = np.deg2rad(train[target])
            rad_tr = np.deg2rad(train[source])
            rad_ev = np.deg2rad(evaluate[source])
            parts = []
            for fn in (np.sin, np.cos):
                parts.append(_fit_predict(
                    base, x_train, fn(rad_y), x_eval,
                    fn(rad_tr) if residual else None, fn(rad_ev) if residual else None))
            preds[target] = np.rad2deg(np.arctan2(parts[0], parts[1])) % 360
            continue
        pred = _fit_predict(base, x_train, train[target], x_eval,
                            train[source] if residual else None,
                            evaluate[source] if residual else None)
        preds[target] = np.clip(pred, LOWER_BOUND, UPPER_BOUND.get(target))
    return preds


def predict_rain_probability(name, train, evaluate, features, target="target_rain"):
    """Train a rain classifier on `train`; return P(rain in 24 h) for `evaluate`."""
    model = make_classifier(name)
    model.fit(train[features], train[target].astype(int))
    return model.predict_proba(evaluate[features])[:, 1]