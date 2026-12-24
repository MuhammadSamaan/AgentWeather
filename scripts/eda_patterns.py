"""Exploratory data analysis (part 2): wind direction rose and persistence analysis.

Reads data/weather_raw.parquet and writes PNG charts to reports/eda/.
Also prints the accuracy of the naive "same value as 24 hours ago" forecast,
which is the baseline every model must beat.
Run from the project root:  python -m scripts.eda_patterns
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
HORIZON = 24
MAX_LAG = 72

METRICS = {
    "us_aqi": "US AQI",
    "pm2_5": "PM2.5",
    "temperature_2m": "Temperature",
    "relative_humidity_2m": "Relative humidity",
    "precipitation": "Precipitation",
    "wind_speed_10m": "Wind speed",
    "uv_index": "UV index",
}
SEASONS = {
    "Winter (Nov-Feb)": [11, 12, 1, 2],
    "Monsoon (Jun-Sep)": [6, 7, 8, 9],
}


def load():
    """Load the local raw snapshot, sorted by time, with a local month column."""
    df = pd.read_parquet(DATA_PATH).sort_values("time").reset_index(drop=True)
    df["month"] = df["time"].dt.tz_convert(LOCAL_TZ).dt.month
    return df


def chart_wind_rose(df):
    """Polar histogram of wind direction (where the wind comes FROM) per season."""
    bins = np.linspace(0, 360, 17)  # 16 compass sectors of 22.5 degrees
    centers = np.deg2rad((bins[:-1] + bins[1:]) / 2)
    fig, axes = plt.subplots(1, 2, subplot_kw={"projection": "polar"}, figsize=(11, 5))
    for ax, (name, months) in zip(axes, SEASONS.items()):
        subset = df[df["month"].isin(months)]
        counts, _ = np.histogram(subset["wind_direction_10m"] % 360, bins=bins)
        ax.bar(centers, counts / counts.sum() * 100, width=np.deg2rad(22.5) * 0.9)
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)
        ax.set_title(f"{name}\n(% of hours by direction the wind blows from)", fontsize=9)
    fig.suptitle("Wind direction rose")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "06_wind_rose.png", dpi=130)
    plt.close(fig)


def autocorrelation(series, max_lag):
    """Pearson correlation of a series with itself shifted by 1..max_lag hours."""
    values = series.to_numpy(dtype=float)
    return [np.corrcoef(values[:-k], values[k:])[0, 1] for k in range(1, max_lag + 1)]


def chart_autocorrelation(df):
    """Autocorrelation of each metric for lags up to 72 hours."""
    lags = np.arange(1, MAX_LAG + 1)
    fig, ax = plt.subplots(figsize=(11, 5))
    for col, label in METRICS.items():
        ax.plot(lags, autocorrelation(df[col], MAX_LAG), label=label, linewidth=1.3)
    for day in (24, 48, 72):
        ax.axvline(day, color="grey", linestyle="--", linewidth=0.7)
    ax.set_xlabel("Lag (hours)")
    ax.set_ylabel("Autocorrelation")
    ax.set_title("How strongly each metric repeats itself (dashed lines = 24 h, 48 h, 72 h)")
    ax.legend(fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "07_autocorrelation.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def naive_baseline_table(df):
    """Accuracy of forecasting 'value 24 h from now = value now' for every metric."""
    rows = []
    for col, label in METRICS.items():
        actual = df[col].shift(-HORIZON)
        valid = actual.notna()
        err = actual[valid] - df[col][valid]
        ss_tot = ((actual[valid] - actual[valid].mean()) ** 2).sum()
        rows.append({
            "metric": label,
            "RMSE": np.sqrt((err ** 2).mean()),
            "MAE": err.abs().mean(),
            "R2": 1 - (err ** 2).sum() / ss_tot,
            "corr_lag24": autocorrelation(df[col], HORIZON)[-1],
        })
    return pd.DataFrame(rows).set_index("metric").round(3)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load()
    chart_wind_rose(df)
    chart_autocorrelation(df)
    print("Naive 24h baseline (forecast = value right now), whole dataset:")
    print(naive_baseline_table(df).to_string())
    print(f"\nCharts saved to {OUT_DIR}/")


if __name__ == "__main__":
    main()