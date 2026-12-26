"""Print which data each registered model version was trained on."""
import os

import hopsworks
import joblib
from dotenv import load_dotenv


def main():
    load_dotenv()
    project = hopsworks.login(host=os.environ["HOPSWORKS_HOST"],
                              project=os.environ["HOPSWORKS_PROJECT"],
                              api_key_value=os.environ["HOPSWORKS_API_KEY"])
    registry = project.get_model_registry()
    models = sorted(registry.get_models("agentweather_bundle"), key=lambda m: m.version)
    for model in models[-3:]:
        path = os.path.join(model.download(), "weather_bundle.joblib")
        bundle = joblib.load(path)
        print("RESULT version", model.version, "trained_until", bundle["trained_until"])


if __name__ == "__main__":
    main()