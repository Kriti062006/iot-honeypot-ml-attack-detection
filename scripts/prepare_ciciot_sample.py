
from pathlib import Path
import pandas as pd

SOURCE = Path.home() / "Downloads" / "MERGED_CSV" / "Merged01.csv"
OUTPUT = Path.home() / "major" / "data" / "processed" / "CICIoT2023" / "ciciot_sample.csv"
SAMPLE_SIZE = 100_000

def main():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(SOURCE, nrows=SAMPLE_SIZE)

    print("Original sample shape:", df.shape)
    print("Rows with missing values:", int(df.isna().any(axis=1).sum()))

    df = df.dropna().copy()

    print("Shape after removing missing rows:", df.shape)
    print("Number of labels:", df["Label"].nunique())

    df.to_csv(OUTPUT, index=False)

    print("\nLabel distribution:")
    print(df["Label"].value_counts().head(10).to_string())
    print(f"\nSaved sample to: {OUTPUT}")

if __name__ == "__main__":
    main()
