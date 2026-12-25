"""Score language only on the frozen FLEURS evaluation sample."""
import csv
import json
import sys
from pathlib import Path

from sklearn.metrics import confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parent


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


truth = read(ROOT / "manifest.csv")
labels = sorted({row["language"] for row in truth})
results = {}
for argument in sys.argv[1:]:
    file = Path(argument)
    rows = read(file)
    predicted = {row["Id"]: row["language"] for row in rows}
    assert len(rows) == len(predicted) == len(truth)
    assert set(predicted) == {row["Id"] for row in truth}
    assert set(predicted.values()) <= set(labels)
    slices = {}
    for condition in ("original", "noise10"):
        selection = [row for row in truth if row["condition"] == condition]
        actual = [row["language"] for row in selection]
        predictions = [predicted[row["Id"]] for row in selection]
        values = f1_score(actual, predictions, labels=labels, average=None, zero_division=0)
        slices[condition] = {
            "n": len(selection),
            "macro_f1": float(values.mean()),
            "f1_by_language": dict(zip(labels, values.tolist())),
            "confusion_rows_true": confusion_matrix(actual, predictions, labels=labels).tolist(),
        }
    results[file.stem] = slices
print(json.dumps({"language_order": labels, "results": results}, indent=2))
