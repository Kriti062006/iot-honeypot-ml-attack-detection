
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

DATA_PATH = Path(
    "data/processed/CICIoT2023/"
    "ciciot_representative_conflict_free.csv"
)
OUTPUT = Path("ml/models/ciciot_rf_size_comparison.json")

print("Loading dataset...")
df = pd.read_csv(DATA_PATH)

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

encoder = LabelEncoder()
y = encoder.fit_transform(y_text)

splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42,
)
train_idx, test_idx = next(splitter.split(X, y, groups))

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]
y_train = y[train_idx]
y_test = y[test_idx]

results = []

for tree_count in [100, 300]:
    print(f"\nTraining Random Forest with {tree_count} trees...")

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("rf", RandomForestClassifier(
            n_estimators=tree_count,
            random_state=42,
            n_jobs=-1,
            class_weight="balanced",
        )),
    ])

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    results.append({
        "trees": tree_count,
        "accuracy": float(accuracy_score(y_test, predictions)),
        "macro_f1": float(f1_score(
            y_test, predictions,
            average="macro", zero_division=0,
        )),
        "weighted_f1": float(f1_score(
            y_test, predictions,
            average="weighted", zero_division=0,
        )),
    })

comparison = pd.DataFrame(results)
print("\n===== RANDOM FOREST COMPARISON =====")
print(comparison.to_string(index=False))

OUTPUT.write_text(json.dumps({
    "train_rows": len(train_idx),
    "test_rows": len(test_idx),
    "shared_groups": len(
        set(groups[train_idx]) & set(groups[test_idx])
    ),
    "results": results,
}, indent=2))

print("\nResults saved to:", OUTPUT)
