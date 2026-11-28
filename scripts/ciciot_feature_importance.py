from pathlib import Path
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "ml" / "models" / "ciciot_random_forest.pkl"

saved = joblib.load(MODEL_PATH)
model = saved["model"]
feature_names = saved["feature_columns"]

forest = model.named_steps["randomforestclassifier"]

importance = pd.DataFrame({
    "feature": feature_names,
    "importance": forest.feature_importances_,
}).sort_values("importance", ascending=False)

print("Top 15 most important features:")
print(importance.head(15).to_string(index=False))

output = ROOT / "ml" / "models" / "ciciot_feature_importance.csv"
importance.to_csv(output, index=False)
print(f"\nSaved to: {output}")
