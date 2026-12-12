"""Train the final deployment bundle on all labelled data and save it locally."""
from pathlib import Path

import joblib

from src.modeling.data import feature_columns, load_features
from src.modeling.final_models import fit_bundle, predict_bundle

BUNDLE_PATH = Path("models/weather_bundle.joblib")


def main():
    df = load_features()
    features = feature_columns(df)
    print(f"Training on {len(df)} labelled rows, up to {df['time'].max()}")
    bundle = fit_bundle(df, features)

    BUNDLE_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(bundle, BUNDLE_PATH)
    print(f"Saved {BUNDLE_PATH} ({BUNDLE_PATH.stat().st_size / 1e6:.1f} MB)")

    # Sanity check: forecast for the last 3 known hours
    sample = df.tail(3)
    print(predict_bundle(bundle, sample).round(2).T)


if __name__ == "__main__":
    main()