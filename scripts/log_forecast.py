"""Compute the latest 24h-ahead forecast and store it in the forecast log."""

import pandas as pd

from src.agents.forecast_tool import get_latest_forecast
from src.config import CITY
from src.store.forecast_log import FORECAST_COLS, append_forecast


def main():
    result = get_latest_forecast()
    print("Forecast result:", result)

    issued_from = pd.to_datetime(result["issued_from_utc"], utc=True)
    row = {
        "city": CITY.lower(),
        "issued_from": issued_from,
        "forecast_for": issued_from + pd.Timedelta(hours=24),
    }
    values = dict(result["forecast"])
    values["rain_probability"] = result["rain_probability"]
    for col in FORECAST_COLS:
        row[col] = float(values[col])

    written = append_forecast(row)
    state = "stored" if written else "already stored, skipped"
    print(f"Forecast issued from {issued_from} for {row['forecast_for']}: {state}")


if __name__ == "__main__":
    main()