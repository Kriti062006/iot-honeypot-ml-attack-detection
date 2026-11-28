
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
)
from sklearn.model_selection import StratifiedGroupKFold

DATA_PATH = Path(
    "data/processed/CICIoT2023/"
    "ciciot_representative_conflict_free.csv"
)
MODEL_PATH = Path("ml/models/ciciot_representative_random_forest.pkl")
OUTPUT_DIR = Path("ml/models")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Loading dataset and saved model...")
df = pd.read_csv(DATA_PATH)
artifact = joblib.load(MODEL_PATH)

X = df.drop(columns=["Label"]).apply(pd.to_numeric, errors="coerce")
X.replace([np.inf, -np.inf], np.nan, inplace=True)
y_text = df["Label"].astype(str)

valid = X.notna().any(axis=1)
X = X.loc[valid].reset_index(drop=True)
y_text = y_text.loc[valid].reset_index(drop=True)

groups = pd.util.hash_pandas_object(
    X.fillna("<MISSING>").astype(str),
    index=False,
).to_numpy()

encoder = artifact["label_encoder"]
y = encoder.transform(y_text)

splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42,
)
train_idx, test_idx = next(splitter.split(X, y, groups))

X_test = X.iloc[test_idx]
y_test = y[test_idx]

print("Recreated test rows:", len(test_idx))
print("Loading predictions...")
predictions = artifact["model"].predict(X_test)

labels = np.arange(len(encoder.classes_))
cm = confusion_matrix(y_test, predictions, labels=labels)

# Save the raw confusion matrix as CSV.
cm_df = pd.DataFrame(
    cm,
    index=encoder.classes_,
    columns=encoder.classes_,
)
csv_path = OUTPUT_DIR / "ciciot_representative_confusion_matrix.csv"
cm_df.to_csv(csv_path)

# Save a readable classification report.
report = classification_report(
    y_test,
    predictions,
    labels=labels,
    target_names=encoder.classes_,
    output_dict=True,
    zero_division=0,
)
report_path = OUTPUT_DIR / "ciciot_representative_classification_report.json"
report_path.write_text(json.dumps(report, indent=2))

# Plot the matrix; normalize by true class to compare classes fairly.
cm_normalized = confusion_matrix(
    y_test,
    predictions,
    labels=labels,
    normalize="true",
)

fig, ax = plt.subplots(figsize=(18, 16))
display = ConfusionMatrixDisplay(
    confusion_matrix=cm_normalized,
    display_labels=encoder.classes_,
)
display.plot(
    ax=ax,
    xticks_rotation="vertical",
    values_format=".2f",
    colorbar=False,
)
plt.title("CICIoT2023 Representative Sample — Normalized Confusion Matrix")
plt.tight_layout()

image_path = OUTPUT_DIR / "ciciot_representative_confusion_matrix.png"
plt.savefig(image_path, dpi=160)
plt.close(fig)

print("\nSaved confusion matrix CSV:", csv_path)
print("Saved classification report:", report_path)
print("Saved confusion matrix plot:", image_path)

# Show the most frequent errors between different classes.
errors = []
for true_i, true_label in enumerate(encoder.classes_):
    for pred_i, pred_label in enumerate(encoder.classes_):
        if true_i != pred_i and cm[true_i, pred_i] > 0:
            errors.append((
                int(cm[true_i, pred_i]),
                true_label,
                pred_label,
            ))

print("\nTop 15 class confusions:")
for count, true_label, pred_label in sorted(errors, reverse=True)[:15]:
    print(f"{true_label} predicted as {pred_label}: {count}")
