"""Score R2 control against R3 arms from per-view dumps (runs/views/TAG/{set}_all.jsonl [+ {set}_v6.jsonl]).

Arms (selection rule conf_len:0.2 throughout, ties to the earlier view):
  R2     : v0,v1,v3 (+ v4,v5 when aspect <= 3.5)
  A_dens : R2 views + v6 densest band on every image (gate unchanged at 3.5)
  B_gate5: R2 views with the gate widened to 5
  AB     : both (reported for information; combine only if A and B help independently)
Paired deltas vs R2 are bootstrapped by source original (2000 resamples).
Usage: python tools/score_r3.py runs/views/aug_b_e8 stress_dev dev_hard clean dev_faint
"""

import csv
import json
from pathlib import Path
import random
import statistics as st
import sys

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from error_breakdown import image_report  # noqa: E402
from select_views import choose  # noqa: E402

REFS = {"stress_dev": "data/stress/dev.csv", "dev_hard": "data/stress/dev_hard.csv",
        "clean": "runs/audit/validation_reference.csv", "dev_faint": "data/stress/dev_faint.csv"}
BASE, GATED = ["v0", "v1", "v3"], ["v4", "v5"]
ARMS = {"R2": (False, 3.5), "A_dens": (True, 3.5), "B_gate5": (False, 5.0), "AB": (True, 5.0)}


def views_for(aspect, dens, gate):
    return BASE + (["v6"] if dens else []) + (GATED if aspect <= gate else [])


def load(out, key):
    rows = {}
    for line in open(out / f"{key}_all.jsonl", encoding="utf-8"):
        r = json.loads(line)
        rows[r["image"]] = r
    extra = out / f"{key}_v6.jsonl"
    if extra.exists():
        for line in open(extra, encoding="utf-8"):
            r = json.loads(line)
            rows[r["image"]]["v6"] = r["v6"]
    return rows


def main():
    out, sets = Path(sys.argv[1]), sys.argv[2:]
    profiles = json.loads(Path("runs/audit/validation_profiles.json").read_text())
    result, blanks = {}, []
    for key in sets:
        meta = {r["image"]: r for r in csv.DictReader(open(REFS[key], encoding="utf-8"))}
        aspect = {k: float(v["aspect"]) if v.get("aspect") else profiles[k][0] for k, v in meta.items()}
        rows = load(out, key)
        ids = sorted(rows)
        picks, reps = {}, {}
        for arm, (dens, gate) in ARMS.items():
            picks[arm] = {k: choose(rows[k], views_for(aspect[k], dens, gate), "conf_len:0.2") for k in ids}
            reps[arm] = {k: image_report(meta[k]["text"], rows[k][picks[arm][k]]["text"]) for k in ids}
        chars = sum(reps["R2"][k]["ref_len"] for k in ids)
        groups = {}
        for k in ids:
            groups.setdefault(meta[k].get("source") or k, []).append(k)
        sources = sorted(groups)
        for arm in ARMS:
            rep = reps[arm]
            entry = {"weighted": round(st.mean(rep[k]["score"] for k in ids), 4),
                     "cer": round(st.mean(rep[k]["cer"] for k in ids), 4),
                     "wer": round(st.mean(rep[k]["wer"] for k in ids), 4),
                     "blanks": sum(rep[k]["empty"] for k in ids),
                     "del_per_char": round(sum(rep[k]["del"] for k in ids) / chars, 4),
                     "ins_per_char": round(sum(rep[k]["ins"] for k in ids) / chars, 4)}
            if arm != "R2":
                delta = {k: rep[k]["score"] - reps["R2"][k]["score"] for k in ids}
                rng = random.Random(0)
                boots = []
                for _ in range(2000):
                    sample = [k for s in (rng.choice(sources) for _ in sources) for k in groups[s]]
                    boots.append(st.mean(delta[k] for k in sample))
                boots.sort()
                changed = [k for k in ids if picks[arm][k] != picks["R2"][k]]
                entry.update(delta=round(st.mean(delta.values()), 4),
                             ci95=[round(boots[50], 4), round(boots[1949], 4)],
                             improved=sum(d < 0 for d in delta.values()),
                             regressed=sum(d > 0 for d in delta.values()),
                             changed_pick=len(changed),
                             v6_picked=sum(picks[arm][k] == "v6" for k in ids),
                             v6_hurt_r2_perfect=sum(picks[arm][k] == "v6" and reps["R2"][k]["score"] == 0
                                                    and delta[k] > 0 for k in ids),
                             v6_hurt=sum(picks[arm][k] == "v6" and delta[k] > 0 for k in ids))
            if key == "dev_hard":
                for n in (1, 2, 3):
                    sub = [k for k in ids if meta[k]["recipe"] == f"lines{n}"]
                    entry[f"del_{n}l"] = round(sum(rep[k]["del"] for k in sub) /
                                               sum(rep[k]["ref_len"] for k in sub), 3)
            result[f"{key}:{arm}"] = entry
        for k in ids:
            if reps["R2"][k]["empty"]:
                blanks.append({"set": key, "image": k, "aspect": round(aspect[k], 2), "ref": meta[k]["text"],
                               **{arm: [picks[arm][k], rows[k][picks[arm][k]]["text"],
                                        round(reps[arm][k]["score"], 3)] for arm in ARMS if arm != "R2"}})
    (out / "summary_r3.json").write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    (out / "blanks_r3.jsonl").write_text("".join(json.dumps(b, ensure_ascii=False) + "\n" for b in blanks),
                                         encoding="utf-8")
    for k, v in result.items():
        print(k, json.dumps(v, ensure_ascii=False))


if __name__ == "__main__":
    main()
