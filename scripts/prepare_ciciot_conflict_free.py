
from pathlib import Path
import pandas as pd

source = Path("data/processed/CICIoT2023/ciciot_sample.csv")
output = Path(
    "data/processed/CICIoT2023/ciciot_conflict_free_sample.csv"
)

df = pd.read_csv(source)
features = [c for c in df.columns if c != "Label"]

print("Original rows:", len(df))

# Identify feature groups that have more than one label.
label_counts = df.groupby(
    features, dropna=False
)["Label"].transform("nunique")

conflicting_mask = label_counts > 1
conflicting_rows = int(conflicting_mask.sum())

# Keep all rows from unambiguous feature groups.
clean = df.loc[~conflicting_mask].copy()

clean.to_csv(output, index=False)

print("Rows in conflicting groups removed:", conflicting_rows)
print("Rows retained:", len(clean))
print("Conflicting groups remaining:",
      int((clean.groupby(features, dropna=False)["Label"]
           .transform("nunique") > 1).sum()))
print("Labels retained:", clean["Label"].nunique())
print("Saved to:", output)
print("\nClass counts:")
print(clean["Label"].value_counts().to_string())
