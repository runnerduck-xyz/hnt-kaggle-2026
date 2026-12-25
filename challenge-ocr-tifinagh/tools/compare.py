"""Paired comparison of two bench runs on identical IDs, bootstrapped by source image.

Usage: python tools/compare.py runs/bench/control_e3/stress_dev runs/bench/cand/stress_dev
Negative delta = candidate better (lower error).
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import random
import statistics


def load(folder):
    with (Path(folder) / "per_image.csv").open(encoding="utf-8", newline="") as handle:
        return {row["image"]: row for row in csv.DictReader(handle)}


def paired(control, candidate, ids, reps, seed):
    groups = defaultdict(list)
    for n in ids:
        groups[control[n]["source"]].append(n)
    keys = sorted(groups)
    def delta(selected):
        names = [n for k in selected for n in groups[k]]
        return statistics.mean(float(candidate[n]["score"]) - float(control[n]["score"])
                               for n in names)
    point = delta(keys)
    rng = random.Random(seed)
    boots = sorted(delta([rng.choice(keys) for _ in keys]) for _ in range(reps))
    better = sum(float(candidate[n]["score"]) < float(control[n]["score"]) - 1e-9 for n in ids)
    worse = sum(float(candidate[n]["score"]) > float(control[n]["score"]) + 1e-9 for n in ids)
    return {"images": len(ids), "sources": len(keys),
            "control": round(statistics.mean(float(control[n]["score"]) for n in ids), 4),
            "candidate": round(statistics.mean(float(candidate[n]["score"]) for n in ids), 4),
            "delta": round(point, 4),
            "ci95": [round(boots[int(0.025 * reps)], 4), round(boots[int(0.975 * reps)], 4)],
            "improved": better, "regressed": worse,
            "empty_control": sum(c == "1" for c in (control[n]["empty"] for n in ids)),
            "empty_candidate": sum(c == "1" for c in (candidate[n]["empty"] for n in ids))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("control")
    parser.add_argument("candidate")
    parser.add_argument("--reps", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    control, candidate = load(args.control), load(args.candidate)
    if control.keys() != candidate.keys():
        raise ValueError("Runs cover different IDs")
    result = {"all": paired(control, candidate, list(control), args.reps, args.seed)}
    for recipe in sorted({r["recipe"] for r in control.values()}):
        ids = [n for n, r in control.items() if r["recipe"] == recipe]
        if recipe != "clean":
            result[f"recipe:{recipe}"] = paired(control, candidate, ids, args.reps, args.seed)
    if any(r["contrast"] for r in control.values()):
        for label, low, high in (("contrast_le_20", -1, 20), ("contrast_gt_20", 20, 1e9)):
            ids = [n for n, r in control.items() if r["contrast"] and low < float(r["contrast"]) <= high]
            if ids:
                result[label] = paired(control, candidate, ids, args.reps, args.seed)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
