import sys

from src.config import CITY
from src.ingestion.open_meteo import fetch_range
from src.store.hopsworks_client import insert_raw


def main(start, end):
    df = fetch_range(start, end)
    df.insert(0, "city", CITY.lower())
    print(f"Fetched {len(df)} rows ({start} -> {end}). Inserting into Hopsworks...")
    insert_raw(df)
    print("Done.")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Usage: python -m scripts.backfill START_DATE END_DATE")
    main(sys.argv[1], sys.argv[2])