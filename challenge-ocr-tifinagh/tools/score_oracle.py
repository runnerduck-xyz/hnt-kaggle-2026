"""Score the known-boundary oracle against the submitted R3 path on a dev composite set.

Usage: python tools/score_oracle.py dev_hard [dev_faint ...]
Inputs per set (runs/oracle/SET): crops_R3.csv (per-line R3, no fill), full_R3_submitted.csv
(R3 on the full composite with FILL_EMPTY, as submitted). The oracle joins line outputs top to
bottom with a space; an all-empty result gets FILL_EMPTY, the same as the submitted path.
Blanks are counted before filling. Missing line: under 35% of the reference line's characters are
matched in the hypothesis. Duplicated line: after removing its best-matching span, at least 50% of
the line is matched again. Bootstrap by image, 2000 resamples.
"""

import csv
import difflib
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


def matched(line, hyp):
    blocks = [b for b in difflib.SequenceMatcher(None, line, hyp, autojunk=False).get_matching_blocks() if b.size]
    hit = sum(b.size for b in blocks)
    if not blocks:
        return 0.0, hyp
    lo, hi = min(b.b for b in blocks), max(b.b + b.size for b in blocks)
    return hit / max(1, len(line)), hyp[:lo] + hyp[hi:]


def line_status(lines, hyp):
    missing = duplicated = 0
    for line in lines:
        ratio, rest = matched(line, hyp)
        if ratio < 0.35:
            missing += 1
        elif matched(line, rest)[0] >= 0.5:
            duplicated += 1
    return missing, duplicated


def summary(ids, reps, blanks, status, nlines):
    chars = sum(reps[k]["ref_len"] for k in ids)
    return {"n": len(ids), "weighted": round(st.mean(reps[k]["score"] for k in ids), 4),
            "cer": round(st.mean(reps[k]["cer"] for k in ids), 4),
            "wer": round(st.mean(reps[k]["wer"] for k in ids), 4),
            "blanks_before_fill": sum(blanks[k] for k in ids),
            "del_per_char": round(sum(reps[k]["del"] for k in ids) / chars, 4),
            "ins_per_char": round(sum(reps[k]["ins"] for k in ids) / chars, 4),
            "lines": sum(nlines[k] for k in ids),
            "missing_lines": sum(status[k][0] for k in ids),
            "duplicated_lines": sum(status[k][1] for k in ids)}


def main():
    train = {r["image"]: normalize(r["text"]) for r in csv.DictReader(open(ROOT / "data/train_meta.csv", encoding="utf-8"))}
    result = {}
    for key in sys.argv[1:]:
        out = ROOT / "runs/oracle" / key
        meta = {r["image"]: r for r in csv.DictReader(open(ROOT / f"data/stress/{key}.csv", encoding="utf-8"))}
        lines_of = json.loads((out / "lines.json").read_text())
        crops = read_rows(out / "crops_R3.csv", require_text=False)
        submitted = read_rows(out / "full_R3_submitted.csv", require_text=False)
        ids = sorted(meta)
        oracle_raw = {k: normalize(" ".join(crops[c] for c in lines_of[k] if c and crops[c])) for k in ids}
        hyps = {"R3_submitted": submitted, "oracle_lines": {k: oracle_raw[k] or FILL_EMPTY for k in ids}}
        blanks = {"R3_submitted": {k: submitted[k] == FILL_EMPTY for k in ids},
                  "oracle_lines": {k: not oracle_raw[k] for k in ids}}
        refs = {k: [train[s] for s in meta[k]["source"].split("+")] for k in ids}
        nlines = {k: len(refs[k]) for k in ids}
        reps = {m: {k: image_report(meta[k]["text"], h[k]) for k in ids} for m, h in hyps.items()}
        status = {m: {k: line_status(refs[k], normalize(h[k]) if not blanks[m][k] else "") for k in ids}
                  for m, h in hyps.items()}
        groups = {"all": ids, **{f"lines{n}": [k for k in ids if nlines[k] == n] for n in (1, 2, 3)}}
        for g, gids in groups.items():
            entry = {m: summary(gids, reps[m], blanks[m], status[m], nlines) for m in hyps}
            delta = [reps["oracle_lines"][k]["score"] - reps["R3_submitted"][k]["score"] for k in gids]
            rng = random.Random(0)
            boots = sorted(st.mean(rng.choice(delta) for _ in delta) for _ in range(2000))
            entry["oracle - R3"] = {"delta": round(st.mean(delta), 4),
                                   "ci95": [round(boots[50], 4), round(boots[1949], 4)],
                                   "improved": sum(d < 0 for d in delta), "regressed": sum(d > 0 for d in delta)}
            result[f"{key}:{g}"] = entry
    (ROOT / "runs/oracle/summary.json").write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n",
                                                   encoding="utf-8")
    for k, v in result.items():
        print(k)
        for m, x in v.items():
            print("  ", m, json.dumps(x, ensure_ascii=False))


if __name__ == "__main__":
    main()
