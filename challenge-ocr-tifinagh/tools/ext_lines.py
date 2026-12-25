"""Paired comparison of two prediction CSVs on an external set, overall and by line count.

Usage: python tools/ext_lines.py SET_DIR BASE_NAME=BASE.csv CAND_NAME=CAND.csv
Line count comes from SET_DIR/composition.csv params.lines when present, else 1.
Bootstrap by image, 2000 resamples (seed 0). Writes nothing; prints JSON.
"""

import csv
import json
from pathlib import Path
import random
import statistics as st
import sys

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from competition import read_rows  # noqa: E402
from error_breakdown import image_report  # noqa: E402


def summarize(ids, rep):
    chars = sum(rep[k]["ref_len"] for k in ids)
    return {"n": len(ids), "weighted": round(st.mean(rep[k]["score"] for k in ids), 4),
            "cer": round(st.mean(rep[k]["cer"] for k in ids), 4),
            "wer": round(st.mean(rep[k]["wer"] for k in ids), 4),
            "blanks": sum(rep[k]["empty"] for k in ids),
            "del_per_char": round(sum(rep[k]["del"] for k in ids) / chars, 4),
            "ins_per_char": round(sum(rep[k]["ins"] for k in ids) / chars, 4)}


def paired(ids, a, b):
    delta = [b[k]["score"] - a[k]["score"] for k in ids]
    rng = random.Random(0)
    boots = sorted(st.mean(rng.choice(delta) for _ in delta) for _ in range(2000))
    return {"delta": round(st.mean(delta), 4), "ci95": [round(boots[50], 4), round(boots[1949], 4)],
            "improved": sum(d < 0 for d in delta), "regressed": sum(d > 0 for d in delta)}


def main():
    root = Path(sys.argv[1])
    (base, base_csv), (cand, cand_csv) = (arg.split("=", 1) for arg in sys.argv[2:4])
    ref = read_rows(root / "reference.csv")
    lines = {k: 1 for k in ref}
    comp = root / "composition.csv"
    if comp.exists():
        for row in csv.DictReader(open(comp, encoding="utf-8")):
            lines[row["image"]] = int(json.loads(row["params"])["lines"])
    preds = {n: read_rows(Path(p), require_text=False) for n, p in ((base, base_csv), (cand, cand_csv))}
    for name, pred in preds.items():
        if pred.keys() != ref.keys():
            raise ValueError(f"{name}: ID set differs from reference")
    reps = {n: {k: image_report(ref[k], p[k]) for k in ref} for n, p in preds.items()}
    out = {}
    groups = {"all": sorted(ref)}
    for n in sorted(set(lines.values())):
        groups[f"lines{n}"] = sorted(k for k in ref if lines[k] == n)
    for g, ids in groups.items():
        out[g] = {base: summarize(ids, reps[base]), cand: summarize(ids, reps[cand]),
                  f"{cand} - {base}": paired(ids, reps[base], reps[cand])}
    out["changed_outputs"] = sum(preds[base][k] != preds[cand][k] for k in ref)
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
