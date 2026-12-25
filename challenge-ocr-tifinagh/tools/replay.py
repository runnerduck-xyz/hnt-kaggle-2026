"""Replay checks for a bundle: full, shuffled-ID and physically halved test runs via predict.sh.

Usage: python tools/replay.py --bundle DIR --data data --out runs/replay_X [--reference ref.csv]
Compares every run to the reference (or to the full run) by image ID and writes report.json.
"""

import argparse
import csv
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from competition import read_rows, write_rows  # noqa: E402


def run(bundle, data, ids_csv, weights, out_csv):
    env = dict(os.environ, DATA_DIR=str(data), TEST_CSV=str(ids_csv), WEIGHTS_DIR=str(weights),
               OUT_CSV=str(out_csv))
    started = perf_counter()
    subprocess.run([os.environ.get("REPLAY_BASH", "bash"), str(bundle / "predict.sh")], env=env, check=True)
    return round(perf_counter() - started, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--skip-full", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    weights = args.bundle / "weights"
    ids = list(read_rows(args.data / "sample_submission.csv"))
    report = {}
    full = args.out / "full.csv"
    if not args.skip_full:
        report["full_seconds"] = run(args.bundle, args.data, args.data / "sample_submission.csv",
                                     weights, full)
    reference = read_rows(args.reference or full, require_text=False)
    shuffled = ids[:]
    random.Random(2026).shuffle(shuffled)
    write_rows(args.out / "shuffled_ids.csv", {n: "" for n in shuffled})
    report["shuffled_seconds"] = run(args.bundle, args.data, args.out / "shuffled_ids.csv",
                                     weights, args.out / "shuffled.csv")
    half = sorted(random.Random(7).sample(ids, len(ids) // 2))
    half_dir = args.out / "half_data"
    if half_dir.exists():
        shutil.rmtree(half_dir)
    (half_dir / "test").mkdir(parents=True)
    source = {p.name: p for p in (args.data / "test").rglob("*.png")}
    for name in half:
        shutil.copy2(source[name], half_dir / "test" / name)
    write_rows(half_dir / "half_ids.csv", {n: "" for n in half})
    report["half_seconds"] = run(args.bundle, half_dir, half_dir / "half_ids.csv", weights,
                                 args.out / "half.csv")
    for label in ("full", "shuffled", "half"):
        path = args.out / f"{label}.csv"
        if not path.exists():
            continue
        rows = read_rows(path, require_text=False)
        with path.open(encoding="utf-8", newline="") as handle:
            order = [r["image"] for r in csv.DictReader(handle)]
        expected = {"full": ids, "shuffled": shuffled, "half": half}[label]
        report[label] = {"rows": len(rows), "order_matches_request": order == expected,
                         "mismatches_vs_reference": sum(rows[n] != reference[n] for n in rows),
                         "empty": sum(not v for v in rows.values())}
    shutil.rmtree(half_dir)
    (args.out / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
