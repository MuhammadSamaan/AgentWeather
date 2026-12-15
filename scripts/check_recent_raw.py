"""Check missing values in the last 7 days of data used by the dashboard."""
import pandas as pd

from src.agents.forecast_tool import load_recent_raw

raw = load_recent_raw()
recent = raw[raw["time"] >= raw["time"].max() - pd.Timedelta(days=7)]
print("Range:", recent["time"].min(), "->", recent["time"].max(), "| rows:", len(recent))
columns = ["us_aqi", "pm2_5", "temperature_2m", "relative_humidity_2m", "wind_speed_10m"]
print("\nMissing values per column:")
print(recent[columns].isna().sum())
print("\nEvery 12th row:")
print(recent[["time"] + columns].iloc[::12].to_string(index=False))