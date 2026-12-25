"""Does averaging two models' open-set scores beat each model alone? Uses saved split npz files that
share identical splits (same seed). Score per model = c_relmaha_ent (mean p-value of rel_maha and
entropy vs that model's own training scores); ensemble = mean of the two models' scores, threshold =
train-quantile q of the ensemble's training scores; class = argmax of averaged softmax.
Usage: python src/ensemble_check.py <tagA> <tagB> [...more tags]
"""
import glob
import sys
from pathlib import Path

import numpy as np

import openset_eval as oe
import prevalence_sweep as P

ROOT = Path(__file__).resolve().parents[1]
M = "c_relmaha_ent"
QS = [0.86, 0.88, 0.90, 0.92, 0.94]


def softmax(l):
    e = np.exp(l - l.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


tags = sys.argv[1:]
splits = sorted({Path(f).stem[len(tags[0]) + 1:] for f in glob.glob(str(ROOT / "results" / f"{tags[0]}_*.npz"))})
res = {name: {q: [] for q in QS} for name in tags + ["ensemble"]}
for sp in splits:
    parts = []
    for t in tags:
        f = ROOT / "results" / f"{t}_{sp}.npz"
        y, pred, known, s_tr, s_ev = P.split_scores(str(f))
        d = np.load(f)
        assert len(parts) == 0 or (d["y_eval"] == parts[0]["y"]).all() and (d["y_fit"] == parts[0]["y_fit"]).all()
        parts.append(dict(y=y, y_fit=d["y_fit"], pred=pred, tr=s_tr[M], ev=s_ev[M], prob=softmax(d["l_eval"])))
        for q in QS:
            K, U = oe.ku(y, np.where(s_ev[M] > np.quantile(s_tr[M], q), oe.UNK, pred), known)
            res[t][q].append(K * U)
    known_ids = np.array(known)
    pred = known_ids[np.mean([p["prob"] for p in parts], 0).argmax(1)] if parts[0]["prob"].shape[1] == len(known) else None
    tr = np.mean([p["tr"] for p in parts], 0)
    ev = np.mean([p["ev"] for p in parts], 0)
    for q in QS:
        K, U = oe.ku(parts[0]["y"], np.where(ev > np.quantile(tr, q), oe.UNK, pred), known)
        res["ensemble"][q].append(K * U)
print(f"{len(splits)} splits: {splits}")
for name, r in res.items():
    print(f"{name:32s} " + "  ".join(f"q{q:.2f} {np.mean(v):.3f}/{np.min(v):.3f}" for q, v in r.items()))
