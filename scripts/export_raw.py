"""Export the raw feature group to a local parquet file for offline analysis.

Hopsworks is only read once; EDA and experiments then work from the local copy.
Run from the project root:  python -m scripts.export_raw
"""

from pathlib import Path

import pandas as pd

from src.store.hopsworks_client import get_feature_store, get_raw_feature_group

OUT_PATH = Path("data/weather_raw.parquet")


def main():
    fs = get_feature_store()
    raw = get_raw_feature_group(fs).read()
    raw["time"] = pd.to_datetime(raw["time"], utc=True)
    raw = raw.drop_duplicates(subset=["city", "time"]).sort_values("time").reset_index(drop=True)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    raw.to_parquet(OUT_PATH, index=False)
    print(f"Saved {len(raw)} rows ({raw['time'].min()} -> {raw['time'].max()}) to {OUT_PATH}")


if __name__ == "__main__":
    main()