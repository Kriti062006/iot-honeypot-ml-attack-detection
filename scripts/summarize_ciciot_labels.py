
from pathlib import Path
import pandas as pd

DATA_DIR = Path.home() / "Downloads" / "MERGED_CSV"

files = sorted(DATA_DIR.glob("*.csv"))

if not files:
    raise FileNotFoundError(f"No CSV files found in {DATA_DIR}")

total_rows = 0
label_counts = {}

for i, file in enumerate(files, start=1):
    print(f"[{i}/{len(files)}] Scanning {file.name}...", flush=True)

    # Read only the label column to reduce memory usage.
    labels = pd.read_csv(file, usecols=["Label"])["Label"]

    total_rows += len(labels)
    counts = labels.value_counts()

    for label, count in counts.items():
        label_counts[label] = label_counts.get(label, 0) + int(count)

summary = pd.Series(label_counts, name="Rows")
summary = summary.sort_values(ascending=False)

output = Path("data/processed/CICIoT2023/full_label_distribution.csv")
output.parent.mkdir(parents=True, exist_ok=True)
summary.to_csv(output, header=True)

print("\n===== FULL DATASET LABEL SUMMARY =====")
print("CSV files scanned:", len(files))
print("Total rows:", f"{total_rows:,}")
print("Unique labels:", len(summary))
print("\nLargest classes:")
print(summary.head(10).to_string())
print("\nSmallest classes:")
print(summary.tail(10).to_string())
print(f"\nFull summary saved to: {output}")
