"""Explain the AQI model with SHAP (global) and LIME (single forecast)."""
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["axes.unicode_minus"] = False  # use a plain "-" for negative numbers
import shap
from lime.lime_tabular import LimeTabularExplainer

from src.labels import pretty_feature
from src.agents.forecast_tool import load_bundle
from src.modeling.data import TEST_START, feature_columns, load_features

TARGET = "target_us_aqi"
OUT_DIR = Path("reports/explain")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_features(refresh=True)  # to use the newest features from Hopsworks
    features = feature_columns(df)
    names = [pretty_feature(c) for c in features]  # readable names for the charts
    bundle = load_bundle()  # same model the dashboard uses (latest registry version)
    model = bundle["targets"][TARGET]["models"][0]  # AQI hgb regressor

    # ---------- SHAP: which features matter overall ----------
    sample = df[df["time"] >= TEST_START].sample(1000, random_state=42)[features]
    shap_values = shap.TreeExplainer(model).shap_values(sample)

    shap.summary_plot(shap_values, sample, feature_names=names, max_display=15, show=False)
    plt.gcf().axes[0].set_xlabel("Effect on predicted AQI (SHAP value)")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "shap_aqi_summary.png", dpi=150)
    plt.close()

    shap.summary_plot(shap_values, sample, feature_names=names, plot_type="bar", max_display=15, show=False)
    plt.gcf().axes[0].set_xlabel("Average effect on predicted AQI")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "shap_aqi_importance.png", dpi=150)
    plt.close()

    importance = (pd.Series(abs(shap_values).mean(axis=0), index=names)
                  .sort_values(ascending=False))
    importance.head(20).round(3).to_csv(OUT_DIR / "shap_aqi_top20.csv", header=["mean_abs_shap"])
    print("Top 10 features by mean |SHAP| (AQI):")
    print(importance.head(10).round(3).to_string())

    # ---------- LIME: why this one forecast ----------
    filled = df[features].fillna(df[features].median())
    explainer = LimeTabularExplainer(filled.to_numpy(), feature_names=names, mode="regression", random_state=42)
    row = filled.iloc[-1]
    explanation = explainer.explain_instance(
        row.to_numpy(), lambda a: model.predict(pd.DataFrame(a, columns=features)),
        num_features=10)
    fig = explanation.as_pyplot_figure()
    ax = fig.axes[0]
    ax.set_title("Main reasons behind the latest AQI forecast", fontsize=11)
    ax.set_xlabel("Effect on AQI (green = higher, red = lower)", fontsize=9)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "lime_aqi_latest.png", dpi=150)
    plt.close()
    print(f"\nLIME explanation for the latest row ({df['time'].iloc[-1]}):")
    for rule, weight in explanation.as_list():
        print(f"  {weight:+.2f}  {rule}")

    lime_table = pd.DataFrame(explanation.as_list(), columns=["rule", "weight"])
    lime_table["row_time"] = df["time"].iloc[-1].strftime("%d %b %Y %H:%M")
    lime_table.to_csv(OUT_DIR / "lime_aqi_latest.csv", index=False)
    print(f"\nSaved charts and CSV to {OUT_DIR}/")


if __name__ == "__main__":
    main()