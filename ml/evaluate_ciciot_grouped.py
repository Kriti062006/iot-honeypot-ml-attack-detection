
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.pipeline import Pipeline

DATA_PATH = Path("data/processed/CICIoT2023/ciciot_sample.csv")
OUTPUT_DIR = Path("ml/models")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Loading CICIoT2023 sample...")
df = pd.read_csv(DATA_PATH)
df.replace([np.inf, -np.inf], np.nan, inplace=True)

# Separate labels and features.
y_text = df["label"] if "label" in df.columns else df["Label"]
X = df.drop(columns=["label", "Label"], errors="ignore")

# Keep numeric features only and remove columns with no usable values.
X = X.apply(pd.to_numeric, errors="coerce")
X.dropna(axis=1, how="all", inplace=True)

# Remove rows where every feature is missing.
valid_rows = X.notna().any(axis=1)
X = X.loc[valid_rows].reset_index(drop=True)
y_text = y_text.loc[valid_rows].astype(str).reset_index(drop=True)

# Create a group ID from feature values only.
# Identical feature rows stay in the same group, even if labels conflict.
X_for_hash = X.fillna("<MISSING>").astype(str)
groups = pd.util.hash_pandas_object(
    X_for_hash, index=False
).astype("uint64").to_numpy()

encoder = LabelEncoder()
y = encoder.fit_transform(y_text)

print(f"Rows: {len(X):,}")
print(f"Features: {X.shape[1]}")
print(f"Classes: {len(encoder.classes_)}")
print(f"Unique feature groups: {len(np.unique(groups)):,}")
print(f"Rows in repeated feature groups: {len(groups) - len(np.unique(groups)):,}")

# Use a group-aware split. Try to preserve class proportions where possible.
splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42,
)

train_idx, test_idx = next(splitter.split(X, y, groups))

X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y[train_idx], y[test_idx]

print(f"\nTraining rows: {len(train_idx):,}")
print(f"Testing rows: {len(test_idx):,}")

# Verify that no feature group occurs in both sets.
train_groups = set(groups[train_idx])
test_groups = set(groups[test_idx])
overlap = train_groups.intersection(test_groups)
print(f"Groups shared between train and test: {len(overlap)}")

pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("model", RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced",
    )),
])

print("\nTraining grouped Random Forest...")
pipeline.fit(X_train, y_train)
predictions = pipeline.predict(X_test)

accuracy = accuracy_score(y_test, predictions)
macro_f1 = f1_score(
    y_test, predictions, average="macro", zero_division=0
)
weighted_f1 = f1_score(
    y_test, predictions, average="weighted", zero_division=0
)

report = classification_report(
    y_test,
    predictions,
    labels=np.arange(len(encoder.classes_)),
    target_names=encoder.classes_,
    output_dict=True,
    zero_division=0,
)

print("\n===== GROUP-AWARE EVALUATION =====")
print(f"Accuracy:   {accuracy:.4f} ({accuracy * 100:.2f}%)")
print(f"Macro F1:   {macro_f1:.4f}")
print(f"Weighted F1:{weighted_f1:.4f}")
print("\nPer-class results:")
print(classification_report(
    y_test,
    predictions,
    labels=np.arange(len(encoder.classes_)),
    target_names=encoder.classes_,
    zero_division=0,
))

results = {
    "evaluation": "StratifiedGroupKFold by identical feature rows",
    "accuracy": float(accuracy),
    "macro_f1": float(macro_f1),
    "weighted_f1": float(weighted_f1),
    "train_rows": int(len(train_idx)),
    "test_rows": int(len(test_idx)),
    "features": int(X.shape[1]),
    "classes": int(len(encoder.classes_)),
    "shared_groups": int(len(overlap)),
    "random_state": 42,
}

with open(OUTPUT_DIR / "ciciot_grouped_metrics.json", "w") as f:
    json.dump(results, f, indent=4)

print("\nMetrics saved to ml/models/ciciot_grouped_metrics.json")
print("Original trained model has not been modified.")
