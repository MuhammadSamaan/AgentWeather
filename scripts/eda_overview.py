"""Exploratory data analysis (part 1): coverage, summary statistics and overview charts.

Reads data/weather_raw.parquet (create it with `python -m scripts.export_raw`)
and writes PNG charts to reports/eda/.
Run from the project root:  python -m scripts.eda_overview
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # render to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATA_PATH = Path("data/weather_raw.parquet")
OUT_DIR = Path("reports/eda")
LOCAL_TZ = "Asia/Karachi"

# metric -> (label with unit, monthly aggregation)
METRICS = {
    "us_aqi": ("US AQI", "mean"),
    "pm2_5": ("PM2.5 (ug/m3)", "mean"),
    "temperature_2m": ("Temperature (C)", "mean"),
    "relative_humidity_2m": ("Relative humidity (%)", "mean"),
    "precipitation": ("Precipitation (mm)", "sum"),
    "wind_speed_10m": ("Wind speed (km/h)", "mean"),
    "uv_index": ("UV index", "mean"),
}
ALL_NUMERIC = [
    "temperature_2m", "relative_humidity_2m", "precipitation", "wind_speed_10m",
    "wind_direction_10m", "us_aqi", "pm2_5", "pm10", "ozone",
    "nitrogen_dioxide", "sulphur_dioxide", "carbon_monoxide", "uv_index",
]

# Axis labels for every numeric column (used by the correlation chart)
PRETTY_NAMES = {
    "temperature_2m": "Temperature (°C)",
    "relative_humidity_2m": "Humidity (%)",
    "precipitation": "Rainfall (mm)",
    "wind_speed_10m": "Wind speed (km/h)",
    "wind_direction_10m": "Wind direction (°)",
    "us_aqi": "US AQI",
    "pm2_5": "PM2.5 (µg/m³)",
    "pm10": "PM10 (µg/m³)",
    "ozone": "Ozone (µg/m³)",
    "nitrogen_dioxide": "NO₂ (µg/m³)",
    "sulphur_dioxide": "SO₂ (µg/m³)",
    "carbon_monoxide": "CO (µg/m³)",
    "uv_index": "UV index",
}


def load():
    """Load the local raw snapshot and add local-time helper columns."""
    df = pd.read_parquet(DATA_PATH)
    local = df["time"].dt.tz_convert(LOCAL_TZ)
    df["local_hour"] = local.dt.hour
    df["month"] = local.dt.month
    df["date"] = local.dt.tz_localize(None).dt.normalize()
    return df


def print_summary(df):
    """Print coverage and per-metric summary statistics."""
    print(f"Rows: {len(df)} | {df['time'].min()} -> {df['time'].max()}")
    stats = df[ALL_NUMERIC].describe().T[["mean", "std", "min", "50%", "max"]]
    print("\nSummary statistics:")
    print(stats.round(2).to_string())
    rainy = (df["precipitation"] >= 0.1).mean()
    print(f"\nShare of hours with rain (>= 0.1 mm): {rainy:.2%}")


def chart_timeseries(df):
    """Daily mean of each metric over the whole period."""
    fig, axes = plt.subplots(len(METRICS), 1, figsize=(12, 2.2 * len(METRICS)), sharex=True)
    for ax, (col, (label, agg)) in zip(axes, METRICS.items()):
        daily = df.groupby("date")[col].agg(agg)
        ax.plot(daily.index, daily.values, linewidth=0.8)
        ax.set_ylabel(label, fontsize=8)
        ax.grid(alpha=0.3)
    axes[0].set_title("Daily overview of all metrics (Karachi)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "01_timeseries_overview.png", dpi=130)
    plt.close(fig)


def chart_daily_cycle(df):
    """Average value by local hour of day (Karachi time, UTC+5)."""
    fig, axes = plt.subplots(2, 4, figsize=(14, 6))
    for ax, (col, (label, _)) in zip(axes.ravel(), METRICS.items()):
        ax.plot(df.groupby("local_hour")[col].mean(), marker="o", markersize=3)
        ax.set_title(label, fontsize=9)
        ax.set_xlabel("Hour (Karachi)", fontsize=8)
        ax.grid(alpha=0.3)
    axes.ravel()[-1].axis("off")
    fig.suptitle("Average daily cycle by hour of day")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "02_daily_cycle.png", dpi=130)
    plt.close(fig)


def chart_monthly(df):
    """Seasonality: monthly mean (monthly total for precipitation)."""
    fig, axes = plt.subplots(2, 4, figsize=(14, 6))
    for ax, (col, (label, agg)) in zip(axes.ravel(), METRICS.items()):
        by_month = df.groupby(["month", df["time"].dt.year])[col].agg(agg).groupby("month").mean()
        ax.bar(by_month.index, by_month.values)
        ax.set_title(label + (" - avg monthly total" if agg == "sum" else " - monthly mean"), fontsize=9)
        ax.set_xticks(range(1, 13))
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.3)
    axes.ravel()[-1].axis("off")
    fig.suptitle("Seasonal pattern by month")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "03_monthly_pattern.png", dpi=130)
    plt.close(fig)


def chart_distributions(df):
    """Histogram of every forecast metric."""
    fig, axes = plt.subplots(2, 4, figsize=(14, 6))
    for ax, (col, (label, _)) in zip(axes.ravel(), METRICS.items()):
        values = df[col]
        if col == "precipitation":
            values = values[values > 0]
            label += " (rainy hours only)"
        ax.hist(values, bins=50)
        ax.set_title(label, fontsize=9)
        ax.grid(alpha=0.3)
    axes.ravel()[-1].axis("off")
    fig.suptitle("Distribution of each metric")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "04_distributions.png", dpi=130)
    plt.close(fig)


def chart_correlation(df):
    """Correlation heatmap across all numeric columns."""
    corr = df[ALL_NUMERIC].corr()
    labels = [PRETTY_NAMES.get(c, c) for c in corr.columns]
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), labels, rotation=45, ha="right", fontsize=9)
    ax.set_yticks(range(len(corr)), labels, fontsize=9)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, shrink=0.8, label="Correlation coefficient")
    ax.set_title("How weather and air-quality variables move together (Karachi)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "05_correlation.png", dpi=130)
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load()
    print_summary(df)
    chart_timeseries(df)
    chart_daily_cycle(df)
    chart_monthly(df)
    chart_distributions(df)
    chart_correlation(df)
    print(f"\nCharts saved to {OUT_DIR}/")


if __name__ == "__main__":
    main()