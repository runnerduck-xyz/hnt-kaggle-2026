"""Score the centered and absolute-level Track B variants on matched folds."""
import csv
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
TRACK = ROOT / "trackb"
SEEDS = (42, 44)
with (ROOT / "grouped_01/folds.csv").open(encoding="utf-8-sig") as file:
    rows = list(csv.DictReader(file))
ids = np.array([row["Id"] for row in rows])
folds = np.array([int(row["fold"]) for row in rows])
categories, labels = np.unique([row["categories"] for row in rows], return_inverse=True)
with np.load(ROOT / "aug_dsp/oof_tta_13.npz") as data:
    dsp = data["noTTA"][:, 5:]
assert dsp.shape == (len(ids), len(categories))
assert abs(f1_score(labels, dsp.argmax(axis=1), average="macro") - 0.5717) < 0.0001


def fold_logits(prefix, fold, seeds):
    logits = []
    for seed in seeds:
        with np.load(TRACK / f"{prefix}_{fold}_{seed}.npz") as data:
            assert np.array_equal(ids[folds == fold], data["ids"])
            logits.append(data["logits"][:, 5:])
    result = np.mean(logits, axis=0)
    assert np.isfinite(result).all()
    return result


def score(actual, pred):
    return f1_score(actual, pred.argmax(axis=1), average="macro", zero_division=0)


def completed_folds():
    return [f for f in range(5) if all(
        (TRACK / f"milabs_{f}_{s}.json").exists() for s in SEEDS
    )]


def main():
    available = completed_folds()
    print(f"Complete matched folds: {available}")
    print("fold,centered_blend,absolute_blend,S5_blend")
    predictions = [[], [], []]
    actual = []
    for fold in available:
        mask = folds == fold
        variants = [
            dsp[mask] + fold_logits("mil", fold, SEEDS),
            dsp[mask] + fold_logits("milabs", fold, SEEDS),
            dsp[mask] + fold_logits("mil", fold, (*SEEDS, 45)),
        ]
        print(f"{fold}," + ",".join(f"{score(labels[mask], x):.5f}" for x in variants))
        actual.append(labels[mask])
        for parts, x in zip(predictions, variants):
            parts.append(x)
    if actual:
        prefix = "pooled" if len(available) == 5 else "partial_only"
        print(prefix + "," + ",".join(
            f"{score(np.concatenate(actual), np.concatenate(parts)):.5f}" for parts in predictions
        ))


if __name__ == "__main__":
    if "--watch" in sys.argv:
        deadline = time.monotonic() + 7200
        last = None
        while True:
            available = completed_folds()
            if available != last:
                main()
                last = available
            if len(available) == 5:
                break
            if time.monotonic() >= deadline:
                print("Timed out waiting for remaining fold outputs.")
                break
            time.sleep(20)
    else:
        main()
