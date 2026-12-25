"""Score candidate prediction CSVs on an external labeled set and pair them on identical IDs.

Usage: python tools/ext_bench.py REFERENCE.csv NAME=PRED.csv [NAME=PRED.csv ...]
The first NAME is the comparison base for paired deltas (bootstrap by image, 2000 resamples).
"""

import json
import random
import statistics as st
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from competition import image_score, read_rows  # noqa: E402


def main():
    reference = read_rows(Path(sys.argv[1]))
    runs = dict(arg.split("=", 1) for arg in sys.argv[2:])
    scores, result = {}, {}
    for name, path in runs.items():
        pred = read_rows(Path(path), require_text=False)
        if pred.keys() != reference.keys():
            raise ValueError(f"{name}: ID set differs from reference")
        rows = {k: image_score(v, pred[k]) for k, v in reference.items()}
        scores[name] = {k: r[0] for k, r in rows.items()}
        result[name] = {"images": len(rows),
                        "weighted": round(st.mean(r[0] for r in rows.values()), 4),
                        "cer": round(st.mean(r[1] for r in rows.values()), 4),
                        "wer": round(st.mean(r[2] for r in rows.values()), 4),
                        "blanks": sum(not pred[k].strip() for k in rows)}
    base = next(iter(runs))
    ids = sorted(reference)
    for name in list(runs)[1:]:
        delta = {k: scores[name][k] - scores[base][k] for k in ids}
        rng = random.Random(0)
        boots = sorted(st.mean(delta[rng.choice(ids)] for _ in ids) for _ in range(2000))
        result[f"{name} - {base}"] = {"delta": round(st.mean(delta.values()), 4),
                                      "ci95": [round(boots[50], 4), round(boots[1949], 4)],
                                      "improved": sum(d < 0 for d in delta.values()),
                                      "regressed": sum(d > 0 for d in delta.values())}
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
