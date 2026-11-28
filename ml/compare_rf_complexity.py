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
OUTPUT_PATH = Path("ml/models/ciciot_rf_complexity_comparison.json")

print("Loading CICIoT2023 dataset...")
df = pd.read_csv(DATA_PATH)

X = df.drop(columns=["Label"]).apply(pd.to_numeric, errors="coerce")
X.replace([np.inf, -np.inf], np.nan, inplace=True)
y_text = df["Label"].astype(str)

valid = X.notna().any(axis=1)
X = X.loc[valid].reset_index(drop=True)
y_text = y_text.loc[valid].reset_index(drop=True)

groups = pd.util.hash_pandas_object(
    X.fillna("<MISSING>").astype(str),
    index=False
).to_numpy()

encoder = LabelEncoder()
y = encoder.fit_transform(y_text)

splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)
train_idx, test_idx = next(splitter.split(X, y, groups))

X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y[train_idx], y[test_idx]

configurations = [
    {
        "name": "Baseline_300",
        "max_depth": None,
        "min_samples_leaf": 1,
    },
    {
        "name": "Limited_depth_25",
        "max_depth": 25,
        "min_samples_leaf": 1,
    },
    {
        "name": "Depth_25_leaf_3",
        "max_depth": 25,
        "min_samples_leaf": 3,
    },
]

results = []

for config in configurations:
    print(f"\nTraining: {config['name']}")

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("rf", RandomForestClassifier(
            n_estimators=300,
            random_state=42,
            n_jobs=-1,
            class_weight="balanced",
            max_depth=config["max_depth"],
            min_samples_leaf=config["min_samples_leaf"],
        )),
    ])

    model.fit(X_train, y_train)

    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)

    result = {
        "configuration": config["name"],
        "max_depth": config["max_depth"],
        "min_samples_leaf": config["min_samples_leaf"],
        "train_accuracy": float(
            accuracy_score(y_train, train_pred)
        ),
        "test_accuracy": float(
            accuracy_score(y_test, test_pred)
        ),
        "train_macro_f1": float(
            f1_score(y_train, train_pred, average="macro",
                     zero_division=0)
        ),
        "test_macro_f1": float(
            f1_score(y_test, test_pred, average="macro",
                     zero_division=0)
        ),
    }

    results.append(result)

print("\n===== RANDOM FOREST COMPLEXITY COMPARISON =====")
print(pd.DataFrame(results).round(4).to_string(index=False))

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
OUTPUT_PATH.write_text(json.dumps({
    "train_rows": len(train_idx),
    "test_rows": len(test_idx),
    "shared_groups": len(
        set(groups[train_idx]) & set(groups[test_idx])
    ),
    "results": results,
}, indent=2))

print("\nResults saved to:", OUTPUT_PATH)
