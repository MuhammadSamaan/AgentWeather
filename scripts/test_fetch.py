from src.ingestion.open_meteo import fetch_range

df = fetch_range("2025-01-01", "2025-01-10")

print(df.head())
print("shape:", df.shape)  # 10 Days x 24 = 240 rows needed
print(df.isna().sum())     # How many values are empty in each column