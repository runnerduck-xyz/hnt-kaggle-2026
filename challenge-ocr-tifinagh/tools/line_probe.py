"""Measure independent decoding of existing v3 line crops on labeled development sets."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
from statistics import mean
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from competition import normalize, write_rows
import infer
import rescue
from score_r3 import load, REFS, views_for
from select_views import choose
from error_breakdown import image_report


IMAGE_DIRS = {
    "clean": Path("data/train/train"),
    "stress_dev": Path("data/stress/dev"),
    "dev_hard": Path("data/stress/dev_hard"),
    "dev_faint": Path("data/stress/dev_faint"),
}


def evaluate_crops(job):
    name, path = job
    crops = rescue.line_strips(path, infer.VIEWS["v3"])
    if len(crops) not in (2, 3) or min(crop.shape[1] for crop in crops) < 64:
        return name, None
    lines = [infer.read_view(crop)[0] for crop in crops]
    if any(len(line.replace(" ", "")) < 3 for line in lines):
        return name, None
    return name, normalize(" ".join(lines))


def compare(ids, labels, baseline, candidate):
    before = [image_report(labels[key], baseline[key]) for key in ids]
    after = [image_report(labels[key], candidate[key]) for key in ids]
    changes = [b["score"] - a["score"] for a, b in zip(before, after)]
    total_chars = sum(row["ref_len"] for row in before)
    return {
        "rows": len(ids),
        "changed": sum(baseline[key] != candidate[key] for key in ids),
        "r3": round(mean(row["score"] for row in before), 5),
        "candidate": round(mean(row["score"] for row in after), 5),
        "delta": round(mean(changes), 5),
        "better": sum(change < 0 for change in changes),
        "worse": sum(change > 0 for change in changes),
        "cer": [round(mean(row["cer"] for row in results), 5) for results in (before, after)],
        "wer": [round(mean(row["wer"] for row in results), 5) for results in (before, after)],
        "deletions_per_char": [round(sum(row["del"] for row in results) / total_chars, 5)
                               for results in (before, after)],
        "insertions_per_char": [round(sum(row["ins"] for row in results) / total_chars, 5)
                                for results in (before, after)],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sets", nargs="+", choices=sorted(IMAGE_DIRS), required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    profiles = json.loads(Path("runs/audit/validation_profiles.json").read_text())
    with ProcessPoolExecutor(max_workers=args.workers, initializer=infer._init,
                             initargs=(str(args.weights), 1, infer.VIEWS, 3.5)) as pool:
        for key in args.sets:
            started = perf_counter()
            with open(REFS[key], encoding="utf-8") as file:
                meta = {row["image"]: row for row in csv.DictReader(file)}
            rows = load(Path("runs/views/aug_b_e8"), key)
            if rows.keys() != meta.keys():
                raise ValueError(f"Cached {key} views do not cover the reference IDs")
            labels = {name: row["text"] for name, row in meta.items()}
            aspects = {name: float(row["aspect"]) if row.get("aspect") else profiles[name][0]
                       for name, row in meta.items()}
            baseline = {}
            for name, row in rows.items():
                selected = choose(row, views_for(aspects[name], True, 3.5), "conf_len:0.2")
                baseline[name] = row[selected]["text"] or infer.FILL_EMPTY
            jobs = [(name, IMAGE_DIRS[key] / name) for name in meta if aspects[name] <= 3.5]
            alternatives = {name: text for name, text in pool.map(evaluate_crops, jobs, chunksize=4)
                            if text is not None}
            candidate = baseline | alternatives
            result = {"paired_vs_r3": compare(list(meta), labels, baseline, candidate),
                      "eligible_crops": len(alternatives)}
            if alternatives:
                merged = {name: rows[name]["v3"]["text"] or infer.FILL_EMPTY for name in alternatives}
                result["same_crop_vs_v3"] = compare(list(alternatives), labels, merged, alternatives)
            for recipe in Counter(row.get("recipe") for row in meta.values()):
                if recipe in ("lines1", "lines2", "lines3"):
                    ids = [name for name, row in meta.items() if row.get("recipe") == recipe]
                    result[recipe] = compare(ids, labels, baseline, candidate)
            result["seconds"] = round(perf_counter() - started, 1)
            write_rows(args.output / f"{key}_r3.csv", baseline)
            write_rows(args.output / f"{key}_line.csv", candidate)
            (args.output / f"{key}.json").write_text(json.dumps(result, indent=2) + "\n")
            print(key, json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
