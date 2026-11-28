
from pathlib import Path
import pandas as pd

source = Path(
    "data/processed/CICIoT2023/ciciot_representative_sample.csv"
)
output = Path(
    "data/processed/CICIoT2023/"
    "ciciot_representative_conflict_free.csv"
)

print("Loading representative sample...")
df = pd.read_csv(source)

features = [c for c in df.columns if c != "Label"]

# Identify feature vectors associated with more than one label.
label_counts = df.groupby(
    features, dropna=False
)["Label"].transform("nunique")

conflicting_mask = label_counts > 1

print("Original rows:", len(df))
print("Rows in conflicting groups:", int(conflicting_mask.sum()))

# Keep only unambiguous feature groups.
clean = df.loc[~conflicting_mask].copy()

clean.to_csv(output, index=False)

print("Rows retained:", len(clean))
print("Classes retained:", clean["Label"].nunique())
print("Conflicting groups remaining:",
      int(clean.groupby(features, dropna=False)["Label"]
          .transform("nunique").gt(1).sum()))
print("Saved to:", output)

print("\nClass counts:")
print(clean["Label"].value_counts().sort_index().to_string())
