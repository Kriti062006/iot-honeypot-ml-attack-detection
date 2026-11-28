
from pathlib import Path
import pandas as pd
import numpy as np

path = Path(
    "data/processed/CICIoT2023/ciciot_representative_sample.csv"
)

print("Loading representative sample...")
df = pd.read_csv(path)

print("\n===== DATASET SHAPE =====")
print("Rows:", f"{len(df):,}")
print("Columns:", len(df.columns))
print("Unique labels:", df["Label"].nunique())

print("\n===== MISSING VALUES =====")
missing = int(df.isna().sum().sum())
print("Total missing cells:", f"{missing:,}")
print("Rows containing missing values:",
      f"{int(df.isna().any(axis=1).sum()):,}")

print("\n===== DUPLICATES =====")
print("Exact duplicate rows:", f"{int(df.duplicated().sum()):,}")

features = [c for c in df.columns if c != "Label"]
X = df[features].replace([np.inf, -np.inf], np.nan)

print("\n===== FEATURE CHECK =====")
print("Feature columns:", len(features))
print("Non-numeric feature columns:",
      X.select_dtypes(exclude="number").columns.tolist())
print("Columns entirely missing:",
      X.columns[X.isna().all()].tolist())

print("\n===== CLASS COUNTS =====")
print(df["Label"].value_counts().sort_index().to_string())

print("\n===== VALIDATION COMPLETE =====")
