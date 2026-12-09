"""Check the chronological split and compute the naive baseline on the test window.

Run from the project root:  python -m scripts.test_split
"""

from src.modeling.baseline import rain_report, regression_report
from src.modeling.data import feature_columns, load_features, time_split


def main():
    df = load_features(refresh=True)
    train, val, test = time_split(df)
    print(f"Dataset: {df.shape} | input features: {len(feature_columns(df))}\n")

    for name, part in (("train", train), ("validation", val), ("test", test)):
        rain = part["target_rain"].mean()
        print(f"{name:<11} rows={len(part):>6} | {part['time'].min()} -> {part['time'].max()} "
              f"| rain hours={int(part['target_rain'].sum()):>4} ({rain:.2%})")

    print("\nNaive 24h baseline on the TEST window:")
    print(regression_report(test).to_string())
    print("\nNaive rain forecast on the TEST window:", rain_report(test))


if __name__ == "__main__":
    main()