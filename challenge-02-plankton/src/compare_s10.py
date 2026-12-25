"""Compare S7, S8 and S10 (CAC) on the 6 standard splits S10 finished before its runtime died.

Same scoring as src/rescore.py (policies val/train, combined p-value scorers), plus
the CAC scores cac_gamma and cac_mind for S10. Run from the challenge root:
  python src/compare_s10.py [--dir results]
Writes <dir>/compare_s10_6splits.csv.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

import openset_eval as oe
import rescore as R

SPLITS = ["0_8", "1_9", "5_12", "6_13", "2_3", "4_7"]  # S10 lacks 10_11
TAGS = ["s7_ce_224_e80_std_s0", "s8_oe_224_e80_std_s0", "s10_cac_224_e80_std_s0"]


def cac(l):
    d = torch.tensor(-l, dtype=torch.float64)
    return {"cac_gamma": (d * (1 - torch.softmax(-d, 1))).min(1).values.numpy(),
            "cac_mind": d.min(1).values.numpy()}


def cac_rows(path):
    d = np.load(path)
    f_fit, f_eval = np.ascontiguousarray(d["f_fit"]), np.ascontiguousarray(d["f_eval"])
    sc = R.LogitScorers(f_fit, d["y_fit"], {f_fit.ctypes.data: d["l_fit"], f_eval.ctypes.data: d["l_eval"]})
    y_eval, is_unk = d["y_eval"], d["y_eval"] == oe.UNK
    pred, known = sc.predict(f_eval), list(np.unique(d["y_fit"]))
    closed = (pred[~is_unk] == y_eval[~is_unk]).mean()
    s_tr, s_ev = cac(d["l_fit"]), cac(d["l_eval"])
    rows = []
    for m in s_ev:
        s, auroc = s_ev[m], roc_auc_score(is_unk, s_ev[m])
        for policy, ref in (("val", s[~is_unk]), ("train", s_tr[m])):
            for q in R.QS:
                K, U = oe.ku(y_eval, np.where(s > np.quantile(ref, q), oe.UNK, pred), known)
                rows.append(dict(method=m, policy=policy, q=q, score=K * U, K=K, U=U,
                                 auroc=auroc, closed_acc=closed))
    return rows


def main(folder):
    rows = []
    for tag in TAGS:
        for sp in SPLITS:
            p = folder / f"{tag}_{sp}.npz"
            rs = R.rescore_split(p) + (cac_rows(p) if "cac" in tag else [])
            for r in rs:
                r.update(run=tag, split=sp)
            rows += rs
    df = pd.DataFrame(rows)
    df.to_csv(folder / "compare_s10_6splits.csv", index=False)
    g = df.groupby(["run", "method", "policy", "q"]).agg(
        score=("score", "mean"), worst=("score", "min"), K=("K", "mean"), U=("U", "mean"),
        auroc=("auroc", "mean"), closed_acc=("closed_acc", "mean")).reset_index()
    best = g.loc[g.groupby(["run", "method", "policy"]).score.idxmax()]
    best = best[~best.method.str.startswith("knn")].sort_values("score", ascending=False)
    pd.set_option("display.width", 220)
    print(best[best.policy == "train"].to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(Path(__file__).resolve().parents[1] / "results"))
    main(Path(ap.parse_args().dir))
