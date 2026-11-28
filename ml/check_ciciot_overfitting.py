import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

DATA_PATH = "data/processed/CICIoT2023/ciciot_representative_conflict_free.csv"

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

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]
y_train = y[train_idx]
y_test = y[test_idx]

model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("rf", RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced"
    ))
])

print("\nTraining Random Forest with 300 trees...")
model.fit(X_train, y_train)

train_predictions = model.predict(X_train)
test_predictions = model.predict(X_test)

print("\n===== OVERFITTING CHECK =====")
print(f"Training rows: {len(train_idx)}")
print(f"Testing rows:  {len(test_idx)}")

print("\nTraining performance:")
print(f"Accuracy: {accuracy_score(y_train, train_predictions):.4f}")
print(
    f"Macro F1: "
    f"{f1_score(y_train, train_predictions, average='macro', zero_division=0):.4f}"
)

print("\nTesting performance:")
print(f"Accuracy: {accuracy_score(y_test, test_predictions):.4f}")
print(
    f"Macro F1: "
    f"{f1_score(y_test, test_predictions, average='macro', zero_division=0):.4f}"
)

print("\nShared feature groups between train and test:",
      len(set(groups[train_idx]) & set(groups[test_idx])))
