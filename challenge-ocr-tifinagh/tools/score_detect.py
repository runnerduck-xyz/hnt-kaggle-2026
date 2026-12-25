"""Score the image-driven line detector against submitted R3 on identical IDs.

Usage: python tools/score_detect.py dev_hard dev_faint stress_dev clean
Inputs per set (runs/detect/SET): crops_R3.csv, lines.json, full_R3_submitted.csv.
Methods:
  R3_submitted : R3 on the full image, with FILL_EMPTY (as submitted)
  detector     : per-band R3 reads joined top to bottom; all-empty -> FILL_EMPTY
  detector_gate: the detector only when it finds >= 2 bands, else R3_submitted (for information)
Reference lines come from the manifest's source originals ('+'-joined); clean uses its reference.
"""

import csv
import json
from pathlib import Path
import random
import statistics as st
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from competition import normalize, read_rows  # noqa: E402
from error_breakdown import image_report  # noqa: E402
from infer import FILL_EMPTY  # noqa: E402
from score_oracle import line_status, summary  # noqa: E402

REFS = {"dev_hard": "data/stress/dev_hard.csv", "dev_faint": "data/stress/dev_faint.csv",
        "stress_dev": "data/stress/dev.csv", "clean": "runs/audit/validation_reference.csv"}


def main():
    train = {r["image"]: normalize(r["text"]) for r in csv.DictReader(open(ROOT / "data/train_meta.csv", encoding="utf-8"))}
    result = {}
    for key in sys.argv[1:]:
        out = ROOT / "runs/detect" / key
        meta = {r["image"]: r for r in csv.DictReader(open(ROOT / REFS[key], encoding="utf-8"))}
        lines_of = json.loads((out / "lines.json").read_text())
        crops = read_rows(out / "crops_R3.csv", require_text=False) if (out / "crops.csv").stat().st_size > 20 else {}
        sub = read_rows(out / "full_R3_submitted.csv", require_text=False)
        ids = sorted(meta)
        det_raw = {k: normalize(" ".join(crops[c] for c in lines_of[k] if crops.get(c))) for k in ids}
        hyps = {"R3_submitted": sub,
                "detector": {k: det_raw[k] or FILL_EMPTY for k in ids},
                "detector_gate": {k: (det_raw[k] or FILL_EMPTY) if len(lines_of[k]) >= 2 else sub[k] for k in ids}}
        blanks = {"R3_submitted": {k: sub[k] == FILL_EMPTY for k in ids},
                  "detector": {k: not det_raw[k] for k in ids},
                  "detector_gate": {k: (not det_raw[k]) if len(lines_of[k]) >= 2 else sub[k] == FILL_EMPTY for k in ids}}
        refs = {k: ([train[s] for s in meta[k]["source"].split("+")] if meta[k].get("source") else
                    [normalize(meta[k]["text"])]) for k in ids}
        nlines = {k: len(refs[k]) for k in ids}
        reps = {m: {k: image_report(meta[k]["text"], h[k]) for k in ids} for m, h in hyps.items()}
        status = {m: {k: line_status(refs[k], "" if blanks[m][k] else normalize(h[k])) for k in ids}
                  for m, h in hyps.items()}
        groups = {"all": ids}
        if key in ("dev_hard", "dev_faint"):
            groups.update({f"lines{n}": [k for k in ids if nlines[k] == n] for n in (1, 2, 3)})
        for g, gids in groups.items():
            entry = {m: summary(gids, reps[m], blanks[m], status[m], nlines) for m in hyps}
            for m in ("detector", "detector_gate"):
                delta = [reps[m][k]["score"] - reps["R3_submitted"][k]["score"] for k in gids]
                rng = random.Random(0)
                boots = sorted(st.mean(rng.choice(delta) for _ in delta) for _ in range(2000))
                entry[f"{m} - R3"] = {"delta": round(st.mean(delta), 4),
                                      "ci95": [round(boots[50], 4), round(boots[1949], 4)],
                                      "improved": sum(d < 0 for d in delta), "regressed": sum(d > 0 for d in delta)}
            result[f"{key}:{g}"] = entry
    (ROOT / "runs/detect/summary.json").write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n",
                                                   encoding="utf-8")
    for k, v in result.items():
        print(k)
        for m, x in v.items():
            print("  ", m, json.dumps(x, ensure_ascii=False))


if __name__ == "__main__":
    main()
