"""Re-score saved per-split features/logits without retraining.

Adds two things to what the benches report:

1. Cutoff policy "train": threshold = q-quantile of the novelty scores of the
   model's own TRAINING images. This is usable at submission time when the
   final model is trained on all labelled data (no held-out knowns left).
   Policy "val" (the benches' policy) uses held-out known images instead.
2. Combined scorers: each score is turned into a p-value against the training
   images' score distribution, then p-values are averaged. Lets feature-space
   and softmax evidence vote.

Usage: python src/rescore.py s1_ce_std_s0 s2_logitnorm_std_s0 [--dir results]
Writes results/rescore_<tag>.csv and prints the best (method, policy, q).
"""
import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import openset_eval as oe

ROOT = Path(__file__).resolve().parents[1]
QS = np.round(np.arange(0.50, 0.995, 0.01), 3)
COMBOS = {
    "c_relmaha_ent": ["rel_maha", "entropy"],
    "c_relmaha_maxlogit": ["rel_maha", "maxlogit"],
    "c_relmaha_maha_ent": ["rel_maha", "maha", "entropy"],
    "c_relmaha_ncm": ["rel_maha", "ncm_cos"],
}


class LogitScorers(oe.Scorers):
    def __init__(self, x_fit, y_fit, lookup):
        super().__init__(x_fit, y_fit)
        self.logits = lambda z: lookup[z.ctypes.data]


def pval(ref, s):
    """Share of reference (training) scores below s: in [0, 1]."""
    return np.searchsorted(np.sort(ref), s, side="left") / len(ref)


def rescore_split(path):
    d = np.load(path)
    f_fit, f_eval = np.ascontiguousarray(d["f_fit"]), np.ascontiguousarray(d["f_eval"])
    y_fit, y_eval = d["y_fit"], d["y_eval"]
    sc = LogitScorers(f_fit, y_fit, {f_fit.ctypes.data: d["l_fit"], f_eval.ctypes.data: d["l_eval"]})
    s_tr, s_ev = sc.score(f_fit), sc.score(f_eval)
    for name, parts in COMBOS.items():
        s_tr[name] = np.mean([pval(s_tr[p], s_tr[p]) for p in parts], 0)
        s_ev[name] = np.mean([pval(s_tr[p], s_ev[p]) for p in parts], 0)
    is_unk = y_eval == oe.UNK
    pred = sc.predict(f_eval)
    known = list(np.unique(y_fit))
    closed = (pred[~is_unk] == y_eval[~is_unk]).mean()
    rows = []
    for m in s_ev:
        s, auroc = s_ev[m], roc_auc_score(is_unk, s_ev[m])
        for policy, ref in (("val", s[~is_unk]), ("train", s_tr[m])):
            for q in QS:
                K, U = oe.ku(y_eval, np.where(s > np.quantile(ref, q), oe.UNK, pred), known)
                rows.append(dict(method=m, policy=policy, q=q, score=K * U, K=K, U=U,
                                 auroc=auroc, closed_acc=closed))
    return rows


def main(tags, folder):
    out = []
    for tag in tags:
        files = sorted(glob.glob(str(folder / f"{tag}_*.npz")))
        rows = []
        for f in files:
            split = Path(f).stem[len(tag) + 1:]
            for r in rescore_split(f):
                r.update(run=tag, split=split)
                rows.append(r)
        df = pd.DataFrame(rows)
        df.to_csv(folder / f"rescore_{tag}.csv", index=False)
        g = df.groupby(["run", "method", "policy", "q"]).agg(
            score=("score", "mean"), worst=("score", "min"), K=("K", "mean"), U=("U", "mean"),
            auroc=("auroc", "mean"), closed_acc=("closed_acc", "mean"),
            n_splits=("split", "nunique")).reset_index()
        best = g.loc[g.groupby(["run", "method", "policy"]).score.idxmax()]
        out.append(best)
        print(f"{tag}: {len(files)} splits")
    t = pd.concat(out).sort_values("score", ascending=False)
    pd.set_option("display.width", 220)
    print(t.head(30).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    return t


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("tags", nargs="+")
    ap.add_argument("--dir", default=str(ROOT / "results"))
    a = ap.parse_args()
    main(a.tags, Path(a.dir))
