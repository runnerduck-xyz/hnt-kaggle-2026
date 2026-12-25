"""How does the best train-policy quantile q move with the unknown share of the test set?

Reweights each saved split's evaluation set (duplicating known / unknown rows) to a
target unknown share, then scores K x U over q exactly like rescore.py.
Usage: python src/prevalence_sweep.py cx_s6_ce_192_e80_std_s0 [--methods c_relmaha_ent rel_maha]
"""
import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd

import openset_eval as oe
import rescore as R

ROOT = Path(__file__).resolve().parents[1]
# target unknown share: (repeat knowns, repeat unknowns) relative to the saved 25 % mix
MIXES = {0.25: (1, 1), 0.33: (2, 3), 0.40: (1, 2), 0.50: (1, 3), 0.60: (2, 9)}


def split_scores(path):
    d = np.load(path)
    f_fit, f_eval = np.ascontiguousarray(d["f_fit"]), np.ascontiguousarray(d["f_eval"])
    sc = R.LogitScorers(f_fit, d["y_fit"], {f_fit.ctypes.data: d["l_fit"], f_eval.ctypes.data: d["l_eval"]})
    s_tr, s_ev = sc.score(f_fit), sc.score(f_eval)
    for name, parts in R.COMBOS.items():
        s_tr[name] = np.mean([R.pval(s_tr[p], s_tr[p]) for p in parts], 0)
        s_ev[name] = np.mean([R.pval(s_tr[p], s_ev[p]) for p in parts], 0)
    return d["y_eval"], sc.predict(f_eval), list(np.unique(d["y_fit"])), s_tr, s_ev


def main(tag, methods):
    rows = []
    for f in sorted(glob.glob(str(ROOT / "results" / f"{tag}_*.npz"))):
        y, pred, known, s_tr, s_ev = split_scores(f)
        unk = y == oe.UNK
        for share, (rk, ru) in MIXES.items():
            rep = np.where(unk, ru, rk)
            yy, pp = np.repeat(y, rep), np.repeat(pred, rep)
            for m in methods:
                s = np.repeat(s_ev[m], rep)
                for q in R.QS:
                    K, U = oe.ku(yy, np.where(s > np.quantile(s_tr[m], q), oe.UNK, pp), known)
                    rows.append(dict(share=share, method=m, q=q, score=K * U, K=K, U=U,
                                     flagged=(s > np.quantile(s_tr[m], q)).mean(), split=Path(f).stem))
    df = pd.DataFrame(rows)
    g = df.groupby(["method", "share", "q"]).agg(score=("score", "mean"), worst=("score", "min"),
                                                  flagged=("flagged", "mean")).reset_index()
    best = g.loc[g.groupby(["method", "share"]).score.idxmax()]
    at92 = g[np.isclose(g.q, 0.92)].set_index(["method", "share"])[["score", "flagged"]]
    best = best.join(at92, on=["method", "share"], rsuffix="_at_q092")
    pd.set_option("display.width", 200)
    print(best.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--methods", nargs="+", default=["c_relmaha_ent", "rel_maha"])
    a = ap.parse_args()
    main(a.tag, a.methods)
