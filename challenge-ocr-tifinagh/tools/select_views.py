"""Evaluate per-image view-selection rules on dumped views (tools/views.py output).

Usage: python tools/select_views.py runs/views/stress_dev.jsonl data/stress/dev.csv \
           [runs/views/clean.jsonl runs/audit/validation_reference.csv ...]
Rules are fixed here and calibrated on dev only; other pairs are reported as checks.
"""

import csv
import json
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from competition import image_score  # noqa: E402


def rule_value(view, rule):
    if not view["text"]:
        return float("-inf")
    mean, chars = view["mean_char_logp"], view["char_frames"]
    if rule == "conf":
        return mean
    if rule == "len":
        return len(view["text"])
    if rule.startswith("conf_len"):
        weight = float(rule.split(":")[1])
        return mean + weight * (chars ** 0.5)
    if rule == "min":
        return view["min_char_logp"]
    raise ValueError(rule)


def choose(row, views, rule, prior=None):
    best = max(views, key=lambda v: (rule_value(row[v], rule), -views.index(v)))
    if prior and row[prior]["text"] and rule_value(row[prior], rule) >= rule_value(row[best], rule) - 0.0:
        return prior
    return best


def evaluate(rows, refs, pick):
    scores = [image_score(refs[r["image"]], r[pick(r)]["text"])[0] for r in rows]
    empty = sum(not r[pick(r)]["text"] for r in rows)
    return round(statistics.mean(scores), 4), empty


def main():
    pairs = list(zip(sys.argv[1::2], sys.argv[2::2]))
    data = []
    for views_path, ref_path in pairs:
        rows = [json.loads(line) for line in open(views_path, encoding="utf-8")]
        with open(ref_path, encoding="utf-8-sig", newline="") as handle:
            refs = {r["image"]: r["text"] for r in csv.DictReader(handle)}
        data.append((views_path, rows, refs))
    view_names = [k for k in data[0][1][0] if k != "image"]
    rules = ["conf", "len", "min", "conf_len:0.02", "conf_len:0.05", "conf_len:0.1"]
    subsets = {"v0+v1": ["v0", "v1"], "v1+v2": ["v1", "v2"], "v1+v3": ["v1", "v3"],
               "v1+v2+v3": ["v1", "v2", "v3"], "all": view_names}
    for path, rows, refs in data:
        print(f"== {path}  ({len(rows)} images)")
        for v in view_names:
            print(f"  single {v:<6}", evaluate(rows, refs, lambda r, v=v: v))
        oracle = statistics.mean(min(image_score(refs[r["image"]], r[v]["text"])[0]
                                     for v in view_names) for r in rows)
        print(f"  oracle all   {oracle:.4f}")
        for label, views in subsets.items():
            line = "  ".join(f"{rule}={evaluate(rows, refs, lambda r: choose(r, views, rule))[0]}"
                             for rule in rules)
            print(f"  {label:<9} {line}")


if __name__ == "__main__":
    main()
