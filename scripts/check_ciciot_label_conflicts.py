from pathlib import Path
import pandas as pd

FILE = Path.home() / "Downloads" / "MERGED_CSV" / "Merged01.csv"

def main():
    df = pd.read_csv(FILE)

    features = [c for c in df.columns if c != "Label"]

    print("Rows:", len(df))
    print("Rows with missing values:", int(df.isna().any(axis=1).sum()))

    # Analyze rows with complete feature values only.
    clean = df.dropna(subset=features)

    # Count feature combinations assigned to more than one label.
    label_counts = clean.groupby(features)["Label"].nunique()
    conflicts = label_counts[label_counts > 1]

    print("Complete rows:", len(clean))
    print("Feature groups with conflicting labels:", len(conflicts))

    print("\nMost frequent labels:")
    print(clean["Label"].value_counts().head(10).to_string())

if __name__ == "__main__":
    main()
