"""Upload the trained model bundle and its metrics to the Hopsworks model registry."""
import os
import shutil
from pathlib import Path

import hopsworks
import pandas as pd
from dotenv import load_dotenv

BUNDLE_PATH = Path("models/weather_bundle.joblib")
UPLOAD_DIR = Path("models/registry_upload")
MODEL_NAME = "agentweather_bundle"
DEFAULT_DESCRIPTION = ("AgentWeather 24h-ahead Karachi forecasts: AQI, temperature, precipitation, "
                       "humidity, UV, wind speed/direction and rain probability (best model per target).")


def flat_metrics():
    """Flatten the test-set metrics into {name: value} for the registry."""
    metrics = {}
    reg = pd.read_csv("reports/metrics_test.csv")
    for _, row in reg.iterrows():
        short = row["target"].replace("target_", "")
        for col in ("rmse", "mae", "r2", "rmse_gain_pct"):
            if col in row and not pd.isna(row[col]):
                metrics[f"{short}_{col}"] = float(row[col])
    rain = pd.read_csv("reports/rain_test.csv").iloc[0]
    for col in ("pr_auc", "roc_auc", "brier", "precision", "recall"):
        metrics[f"rain_{col}"] = float(rain[col])
    return metrics


def register(metrics, description=DEFAULT_DESCRIPTION):
    """Upload models/weather_bundle.joblib as a new registry version; return the version."""
    load_dotenv()
    project = hopsworks.login(host=os.environ["HOPSWORKS_HOST"],
                              project=os.environ["HOPSWORKS_PROJECT"],
                              api_key_value=os.environ["HOPSWORKS_API_KEY"])
    registry = project.get_model_registry()

    if UPLOAD_DIR.exists():
        shutil.rmtree(UPLOAD_DIR)
    UPLOAD_DIR.mkdir(parents=True)
    shutil.copy(BUNDLE_PATH, UPLOAD_DIR / BUNDLE_PATH.name)
    for report in ("metrics_test.csv", "rain_test.csv", "model_selection_val.csv"):
        shutil.copy(Path("reports") / report, UPLOAD_DIR / report)

    model = registry.python.create_model(name=MODEL_NAME, metrics=metrics, description=description)
    model.save(str(UPLOAD_DIR))
    return model.version


def main():
    print(f"Registered '{MODEL_NAME}' version {register(flat_metrics())}")


if __name__ == "__main__":
    main()