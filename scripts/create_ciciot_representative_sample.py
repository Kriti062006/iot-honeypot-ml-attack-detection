
from pathlib import Path
import random
import pandas as pd

DATA_DIR = Path.home() / "Downloads" / "MERGED_CSV"
OUTPUT = Path(
    "data/processed/CICIoT2023/ciciot_representative_sample.csv"
)

TARGET_PER_CLASS = 5000
CHUNK_SIZE = 100_000
SEED = 42

rng = random.Random(SEED)
reservoirs = {}
seen_counts = {}

files = sorted(DATA_DIR.glob("*.csv"))
if not files:
    raise FileNotFoundError(f"No CSV files found in {DATA_DIR}")

for file_index, file in enumerate(files, start=1):
    print(f"[{file_index}/{len(files)}] Scanning {file.name}", flush=True)

    for chunk in pd.read_csv(file, chunksize=CHUNK_SIZE):
        if "Label" not in chunk.columns:
            raise ValueError(f"Label column missing in {file}")

        for label, group in chunk.groupby("Label", sort=False):
            if label not in reservoirs:
                reservoirs[label] = []
                seen_counts[label] = 0

            reservoir = reservoirs[label]

            # Process each record independently using reservoir sampling.
            for row in group.itertuples(index=False, name=None):
                seen_counts[label] += 1
                count = seen_counts[label]

                if len(reservoir) < TARGET_PER_CLASS:
                    reservoir.append(row)
                else:
                    position = rng.randrange(count)
                    if position < TARGET_PER_CLASS:
                        reservoir[position] = row

columns = None
frames = []

# Read column names from the first CSV for consistent output.
columns = pd.read_csv(files[0], nrows=0).columns.tolist()

for label, rows in reservoirs.items():
    if rows:
        frames.append(pd.DataFrame(rows, columns=columns))

result = pd.concat(frames, ignore_index=True)
result = result.sample(frac=1, random_state=SEED).reset_index(drop=True)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
result.to_csv(OUTPUT, index=False)

print("\n===== REPRESENTATIVE SAMPLE =====")
print("Files scanned:", len(files))
print("Rows sampled:", len(result))
print("Classes sampled:", result["Label"].nunique())
print("\nClass counts:")
print(result["Label"].value_counts().sort_index().to_string())
print("\nAvailable records per class:")
for label in sorted(seen_counts):
    print(f"{label}: {seen_counts[label]:,} available; "
          f"{len(reservoirs[label]):,} sampled")

print(f"\nSaved to: {OUTPUT}")
