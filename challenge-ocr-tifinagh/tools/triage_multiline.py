"""Triage the worst multi-line dev_hard items under R3 into failure classes.

(a) band: the v3/v6 band finder returns fewer bands than true lines and a whole line is dropped
(b) recog: band count >= true lines, but a line is dropped or misread
(c) order: every line is recovered, but in the wrong order
Per-line recovery is the best local alignment (difflib) of each reference line inside the hypothesis.
Usage: python tools/triage_multiline.py [N=30]
"""

import csv
import difflib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import baseline  # noqa: E402
import rescue  # noqa: E402
from error_breakdown import image_report  # noqa: E402
from select_views import choose  # noqa: E402

V3 = {"denoise": 1, "open": 1, "denoise_div": 3, "thr": 80}


def band_count(path):
    from PIL import Image
    gray = Image.open(path).convert("L")
    ink, _ = rescue.ink_map(gray, V3)
    mask = rescue.band_mask(np.asarray(baseline.deskew(ink)), V3)
    return sum(len(b) >= 3 for b in rescue.find_bands(mask, V3))


def recovery(line, hyp):
    match = difflib.SequenceMatcher(None, line, hyp, autojunk=False)
    blocks = match.get_matching_blocks()
    hit = sum(b.size for b in blocks)
    first = next((b.b for b in blocks if b.size >= 2), None)
    return hit / max(1, len(line)), first


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    labels = {r["image"]: r["text"] for r in csv.DictReader(open(ROOT / "data/train_meta.csv", encoding="utf-8"))
              if "text" in r} or {}
    meta = {r["image"]: r for r in csv.DictReader(open(ROOT / "data/stress/dev_hard.csv", encoding="utf-8"))}
    out = ROOT / "runs/views/aug_b_e8"
    rows = {}
    for line in open(out / "dev_hard_all.jsonl", encoding="utf-8"):
        r = json.loads(line)
        rows[r["image"]] = r
    for line in open(out / "dev_hard_v6.jsonl", encoding="utf-8"):
        r = json.loads(line)
        rows[r["image"]]["v6"] = r["v6"]
    scored = []
    for k, r in rows.items():
        m = meta[k]
        if m["recipe"] == "lines1":
            continue
        a = float(m["aspect"])
        views = ["v0", "v1", "v3", "v6"] + (["v4", "v5"] if a <= 3.5 else [])
        pick = choose(r, views, "conf_len:0.2")
        scored.append((image_report(m["text"], r[pick]["text"])["score"], k, pick))
    scored.sort(reverse=True)
    result, counts = [], {}
    for score, k, pick in scored[:n]:
        m = meta[k]
        lines = [labels[s] for s in m["source"].split("+")]
        hyp = rows[k][pick]["text"]
        rec = [recovery(line, hyp) for line in lines]
        bands = band_count(ROOT / "data/stress/dev_hard" / k)
        dropped = [i for i, (ratio, _) in enumerate(rec) if ratio < 0.35]
        starts = [s for ratio, s in rec if ratio >= 0.35 and s is not None]
        if not dropped and starts != sorted(starts):
            cls = "c_order"
        elif dropped and bands < len(lines):
            cls = "a_band"
        elif dropped:
            cls = "b_recog_drop"
        else:
            cls = "b_recog_misread"
        counts[cls] = counts.get(cls, 0) + 1
        result.append({"image": k, "score": round(score, 3), "lines": len(lines), "bands_v3": bands,
                       "aspect": float(m["aspect"]), "contrast": float(m["contrast"]), "pick": pick,
                       "line_recovery": [round(x, 2) for x, _ in rec], "class": cls})
    (out / "triage_multiline.json").write_text(json.dumps({"counts": counts, "items": result}, indent=1) + "\n")
    print(json.dumps(counts))
    for x in result:
        print(x["image"], x["score"], f"L{x['lines']} bands={x['bands_v3']}", x["pick"], x["line_recovery"],
              x["class"], f"contrast={x['contrast']}")


if __name__ == "__main__":
    main()
