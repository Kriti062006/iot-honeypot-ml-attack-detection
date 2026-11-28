
import json
from pathlib import Path
import pandas as pd

original_path = Path("ml/models/ciciot_grouped_metrics.json")
clean_path = Path("ml/models/ciciot_conflict_free_metrics.json")

original = json.loads(original_path.read_text())
clean = json.loads(clean_path.read_text())

comparison = pd.DataFrame([
    {
        "Experiment": "Original sample",
        "Accuracy (%)": original["accuracy"] * 100,
        "Macro F1": original["macro_f1"],
        "Weighted F1": original["weighted_f1"],
        "Training rows": original["train_rows"],
        "Testing rows": original["test_rows"],
        "Classes": original["classes"],
        "Shared groups": original["shared_groups"],
    },
    {
        "Experiment": "Conflict-free sample",
        "Accuracy (%)": clean["accuracy"] * 100,
        "Macro F1": clean["macro_f1"],
        "Weighted F1": clean["weighted_f1"],
        "Training rows": clean["train_rows"],
        "Testing rows": clean["test_rows"],
        "Classes": clean["classes"],
        "Shared groups": clean["shared_groups"],
    },
])

output = Path("ml/models/ciciot_experiment_comparison.csv")
comparison.to_csv(output, index=False)

print(comparison.round(4).to_string(index=False))
print(f"\nComparison saved to: {output}")
