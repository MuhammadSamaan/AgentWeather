from src.ingestion.cross_check import append_log, describe, source_check
from src.ingestion.open_meteo import fetch_recent

def main():
    reference = fetch_recent(1).iloc[-1]
    result = source_check(reference)
    print(describe(result))
    append_log(result)
    print("Saved to reports/source_check.csv")


if __name__ == "__main__":
    main()
