"""Delete the weather_features feature group so it can be rebuilt from scratch."""

from src.store.features_store import FEATURES_FG_NAME, FEATURES_FG_VERSION
from src.store.hopsworks_client import get_feature_store


def main():
    fs = get_feature_store()
    fg = fs.get_feature_group(FEATURES_FG_NAME, version=FEATURES_FG_VERSION)
    fg.delete()
    print(f"Feature group '{FEATURES_FG_NAME}' deleted.")


if __name__ == "__main__":
    main()