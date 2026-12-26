from src.ingestion.open_meteo import fetch_recent


def main():
    df = fetch_recent(past_days=7)
    print(f"Rows fetched: {len(df)}")
    print(f"Time range: {df['time'].min()} -> {df['time'].max()}")
    print(f"Duplicate timestamps: {df['time'].duplicated().sum()}")
    print(f"Columns ({len(df.columns)}): {list(df.columns)}")
    print("\nNulls per column:")
    print(df.isna().sum())
    print("\nLast 3 rows:")
    print(df.tail(3).to_string(index=False))


if __name__ == "__main__":
    main()