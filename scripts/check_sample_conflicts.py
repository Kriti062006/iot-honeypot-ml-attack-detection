
import pandas as pd
from pathlib import Path

path = Path("data/processed/CICIoT2023/ciciot_sample.csv")
df = pd.read_csv(path)

features = [c for c in df.columns if c != "Label"]

# Count distinct labels assigned to each exact feature vector.
label_counts = df.groupby(features, dropna=False)["Label"].nunique()
conflicts = label_counts[label_counts > 1]

print("Total sample rows:", len(df))
print("Unique feature groups:", len(label_counts))
print("Groups with conflicting labels:", len(conflicts))
print("Rows belonging to conflicting groups:",
      int(label_counts.reindex(conflicts.index).sum()))

if len(conflicts):
    print("\nExamples of conflicting feature groups:")
    example_features = conflicts.index[:3]
    for i, feature_values in enumerate(example_features, start=1):
        if not isinstance(feature_values, tuple):
            feature_values = (feature_values,)
        mask = pd.Series(True, index=df.index)
        for col, value in zip(features, feature_values):
            if pd.isna(value):
                mask &= df[col].isna()
            else:
                mask &= df[col].eq(value)
        print(f"\nExample {i}:")
        print(df.loc[mask, ["Label"]].value_counts().to_string())
