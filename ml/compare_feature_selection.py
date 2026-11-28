
import json
from pathlib import Path

import joblib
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
IMPORTANCE_PATH = Path("ml/models/ciciot_feature_importance.csv")
OUTPUT_DIR = Path("ml/models")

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
    n_splits=5, shuffle=True, random_state=42
)
train_idx, test_idx = next(splitter.split(X, y, groups))

importance = pd.read_csv(IMPORTANCE_PATH)
ranked = importance.sort_values(
    "importance", ascending=False
)["feature"].tolist()

# Retain only feature names available in this dataset.
selected = [name for name in ranked if name in X.columns][:20]

if len(selected) != 20:
    raise ValueError(
        f"Expected 20 available ranked features, found {len(selected)}."
    )

def evaluate(features, name):
    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("rf", RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            n_jobs=-1,
            class_weight="balanced",
        )),
    ])

    model.fit(X.iloc[train_idx][features], y[train_idx])
    predictions = model.predict(X.iloc[test_idx][features])

    return {
        "experiment": name,
        "feature_count": len(features),
        "accuracy": float(accuracy_score(y[test_idx], predictions)),
        "macro_f1": float(f1_score(
            y[test_idx], predictions,
            average="macro", zero_division=0
        )),
        "weighted_f1": float(f1_score(
            y[test_idx], predictions,
            average="weighted", zero_division=0
        )),
    }

print("Training baseline with all 39 features...")
baseline = evaluate(list(X.columns), "All 39 features")

print("Training model with top 20 selected features...")
reduced = evaluate(selected, "Top 20 features")

results = {
    "split": "Same StratifiedGroupKFold split, random_state=42",
    "train_rows": len(train_idx),
    "test_rows": len(test_idx),
    "shared_groups": len(
        set(groups[train_idx]) & set(groups[test_idx])
    ),
    "selected_features": selected,
    "results": [baseline, reduced],
}

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
output = OUTPUT_DIR / "ciciot_feature_selection_comparison.json"
output.write_text(json.dumps(results, indent=2))

print("\n===== FEATURE SELECTION COMPARISON =====")
print(pd.DataFrame(results["results"]).to_string(index=False))
print("\nSelected features:")
print(", ".join(selected))
print("\nSaved to:", output)
