from pathlib import Path
import pandas as pd

DATA_DIR = Path.home() / "Downloads" / "MERGED_CSV"
SAMPLE_ROWS = 100_000

def main():
    parts = []
    remaining = SAMPLE_ROWS

    for file in sorted(DATA_DIR.glob("*.csv")):
        if remaining <= 0:
            break
        chunk = pd.read_csv(file, nrows=remaining)
        parts.append(chunk)
        remaining -= len(chunk)

    df = pd.concat(parts, ignore_index=True)

    feature_cols = [c for c in df.columns if c != "Label"]

    label_counts = df.groupby(
        feature_cols, dropna=False
    )["Label"].nunique()

    conflicting_features = label_counts[label_counts > 1].index

    if len(conflicting_features) == 0:
        print("No conflicting labels found.")
        return

    examples = (
        df.set_index(feature_cols)
        .loc[conflicting_features[:5]]
        .reset_index()
    )

    print("Examples of identical features with different labels:")
    print(examples[feature_cols[-5:] + ["Label"]].to_string(index=False))

if __name__ == "__main__":
    main()
