"""Score R1/R2 recipes from 5-view dumps. Usage: python tools/score_views.py OUT_DIR TAG SET [SET...]"""

import csv
import json
from pathlib import Path
import statistics as st
import sys

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from competition import image_score  # noqa: E402
from error_breakdown import image_report  # noqa: E402
from select_views import choose  # noqa: E402

REFS = {"stress_dev": "data/stress/dev.csv", "dev_hard": "data/stress/dev_hard.csv",
        "clean": "runs/audit/validation_reference.csv", "final": "data/stress/final.csv"}
BASE, GATED, GATE = ["v0", "v1", "v3"], ["v0", "v1", "v3", "v4", "v5"], 3.5


def main():
    out, tag, sets = Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
    profiles = json.loads(Path("runs/audit/validation_profiles.json").read_text())
    result = {}
    for key in sets:
        meta = {r["image"]: r for r in csv.DictReader(open(REFS[key], encoding="utf-8"))}
        aspect = {k: float(v["aspect"]) if v.get("aspect") else profiles[k][0] for k, v in meta.items()}
        rows = [json.loads(line) for line in open(out / f"{key}_all.jsonl", encoding="utf-8")]
        recipes = {
            "R1": lambda r: choose(r, BASE, "conf_len:0.2"),
            "R2": lambda r: choose(r, GATED if aspect[r["image"]] <= GATE else BASE, "conf_len:0.2"),
        }
        for name, pick in recipes.items():
            reps = [image_report(meta[r["image"]]["text"], r[pick(r)]["text"]) for r in rows]
            entry = {"score": round(st.mean(x["score"] for x in reps), 4),
                     "cer": round(st.mean(x["cer"] for x in reps), 4),
                     "wer": round(st.mean(x["wer"] for x in reps), 4),
                     "empty": sum(x["empty"] for x in reps)}
            if key == "dev_hard":
                for lines in (1, 2, 3):
                    sub = [x for x, r in zip(reps, rows) if meta[r["image"]]["recipe"] == f"lines{lines}"]
                    entry[f"del_per_char_{lines}l"] = round(sum(x["del"] for x in sub) /
                                                            sum(x["ref_len"] for x in sub), 3)
            result[f"{key}:{name}"] = entry
    (out / "summary_r12.json").write_text(json.dumps(result, indent=1) + "\n")
    print(tag, "  ".join(f"{k}={v['score']}/e{v['empty']}" for k, v in result.items()))
    if any(k.startswith("dev_hard") for k in result):
        print("   dev_hard deletions/char by lines R2:",
              {k: v for k, v in result["dev_hard:R2"].items() if k.startswith("del")})


if __name__ == "__main__":
    main()
