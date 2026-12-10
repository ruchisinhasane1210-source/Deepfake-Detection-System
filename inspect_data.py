from config import ASV_PARQUET
import pandas as pd

df = pd.read_parquet(ASV_PARQUET)

print("Shape:", df.shape)
print("\nColumn names:")
print(df.columns.tolist())
print("\nFirst few rows:")
print(df.head())
print("\nData types:")
print(df.dtypes)