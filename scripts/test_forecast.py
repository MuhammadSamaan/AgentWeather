"""Print the latest 24 h forecast as JSON."""
import json

from src.agents.forecast_tool import get_latest_forecast

if __name__ == "__main__":
    print(json.dumps(get_latest_forecast(), indent=2))