
from pathlib import Path
import pandas as pd

path = Path(
    "data/processed/CICIoT2023/ciciot_representative_sample.csv"
)

df = pd.read_csv(path)
features = [c for c in df.columns if c != "Label"]

# Count the distinct labels assigned to each feature vector.
label_counts = df.groupby(
    features, dropna=False
)["Label"].nunique()

conflicts = label_counts[label_counts > 1]

print("Total rows:", len(df))
print("Unique feature groups:", len(label_counts))
print("Groups with conflicting labels:", len(conflicts))

conflict_rows = df.merge(
    conflicts.rename("label_count").reset_index()[features],
    on=features,
    how="inner",
)
print("Rows belonging to conflicting groups:", len(conflict_rows))

if not conflict_rows.empty:
    print("\nExample conflicting labels:")
    print(
        conflict_rows.groupby(features, dropna=False)["Label"]
        .agg(lambda labels: sorted(set(labels)))
        .head(5)
        .to_string()
    )
