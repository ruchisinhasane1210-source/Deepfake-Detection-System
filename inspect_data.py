import pandas as pd

df = pd.read_parquet(r"D:\Ruchi\Ruchi_Study\SY_IT-E_Ruchi\EDI\archive (1)\ASVspoof2021_train_mfcc.parquet")

print("Shape:", df.shape)
print("\nColumn names:")
print(df.columns.tolist())
print("\nFirst few rows:")
print(df.head())
print("\nData types:")
print(df.dtypes)