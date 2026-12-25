"""Score relaxed-decode fallback outputs on R2-empty images (empty scores 1.0).

Usage: python tools/score_blankfb.py runs/blankfb/dev_faint.jsonl data/stress/dev_faint.csv [...]
Pairs of (jsonl, manifest). Reports mean per-image score on the empty subset per tau, the
number improved / worsened vs empty, and the implied change in the full-set mean.
"""

import csv
import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from competition import image_score  # noqa: E402


def main():
    pairs = list(zip(sys.argv[1::2], sys.argv[2::2]))
    for rows_path, manifest in pairs:
        refs = {r["image"]: r["text"] for r in csv.DictReader(open(manifest, encoding="utf-8"))}
        rows = [json.loads(line) for line in open(rows_path, encoding="utf-8")]
        print(f"== {rows_path}: {len(rows)} R2-empty of {len(refs)}")
        if not rows:
            continue
        for key in [k for k in rows[0] if k.startswith("tau")]:
            scored = [image_score(refs[r["image"]], r[key]) for r in rows]
            s = [x[0] for x in scored]
            nonempty = sum(bool(r[key]) for r in rows)
            print(f"  {key:<6} subset={st.mean(s):.4f} cer={st.mean(x[1] for x in scored):.3f} "
                  f"wer={st.mean(x[2] for x in scored):.3f} nonempty={nonempty} "
                  f"better={sum(v < 1 for v in s)} full_set_delta={(sum(s) - len(s)) / len(refs):+.4f}")


if __name__ == "__main__":
    main()
