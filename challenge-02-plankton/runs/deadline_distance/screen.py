"""Train-only novelty score screen. CPU, standard folds only, fixed train q=.92."""
import os
import sys
from pathlib import Path

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "2"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

torch.set_num_threads(2)
torch.set_num_interop_threads(1)
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "bundle"), str(ROOT / "src")]
import common as C
from openset_eval import ku


def balanced_proxy(y, prediction, classes):
    """Sensitivity only. Preserve unknown share, equalize true known class mass."""
    known = y != C.UNK
    weights = np.ones_like(y, dtype=np.float64)
    weights[known] = known.sum() / (len(classes) * np.bincount(y)[y[known]])
    cm = np.bincount(y * 15 + prediction, weights, minlength=225).reshape(15, 15)
    ix = np.append(classes, C.UNK)
    f1 = 2 * cm.diagonal()[ix] / (cm.sum(0) + cm.sum(1))[ix]
    return f1[:-1].mean() * f1[-1]


def score_fold(path, arm, pair):
    with np.load(path) as d:
        y = d["y_eval"]
        classes, index = np.unique(d["y_fit"], return_inverse=True)
        fit = torch.from_numpy(index).long()
        n = len(fit)
        f, l = [torch.tensor(np.concatenate([d[k+"_fit"], d[k+"_eval"]])).float()
                for k in ("f", "l")]
    C.N_CLS = len(classes)
    assert l.shape[1] == len(classes) == 12
    assert not set(pair).intersection(classes)
    assert set(y) == set(classes) | {C.UNK}
    pred = l.argmax(1)
    labels = classes[pred[n:].numpy()]
    unk = y == C.UNK
    rare = np.isin(y, [8, 9, 12, 13])
    st = C.fit_stats(f[:n], fit)
    base_scores = C.raw_scores(f, l, st)
    def ranks(s):
        ref = torch.quantile(s[:n], torch.linspace(0, 1, 201))
        return torch.searchsorted(ref, s.contiguous()).float() / len(ref)
    r, e = (ranks(base_scores[k]) for k in ("rel_maha", "entropy"))
    base = (r + e) / 2
    z = F.normalize(f, dim=1)
    means = F.normalize(st["stat_means"], dim=1)
    cosine_distance = (1 - z @ means.T).clamp_min(1e-7)
    within = cosine_distance[torch.arange(n), fit]
    counts = fit.bincount()
    spread = (torch.bincount(fit, weights=within) + 128 * within.mean()) / (counts + 128)
    scaled = cosine_distance / spread
    first, second = scaled.topk(2, largest=False).values.T
    v1, v2 = l.topk(2).values.T
    custom = {
        "plain": cosine_distance.min(1).values,
        "scaled": first,
        "assigned": scaled[torch.arange(len(f)), pred],
        "ratio": first / second,
        "gap": first - second,
        "logit_gap": v2 - v1,
        "norm_logit": (v2 - v1) / l.norm(dim=1).clamp_min(1e-7),
        "maha": base_scores["maha"],
    }
    methods = {"baseline": base}
    for name, raw in custom.items():
        rank = ranks(raw)
        methods[name + "+baseline"] = (r + e + rank) / 3
        methods[name + "+rel"] = (r + rank) / 2
    dz = z[:,None,:] - st["stat_means"][None]
    d2 = torch.einsum("bcd,de,bce->bc", dz, st["stat_prec"], dz)
    dist = d2[torch.arange(n),fit]
    for prior in (64,256):
        radius = (torch.bincount(fit, weights=dist) + prior * dist.mean()) / (counts + prior)
        # Preserve class identities. Correct only the novelty distance, not the predicted label.
        corrected = d2 / radius[None]
        methods[f"m{prior}+baseline"] = (r + e + ranks(corrected.min(1).values)) / 3
        methods[f"m{prior}assigned+baseline"] = (r + e + ranks(corrected[torch.arange(len(f)), pred])) / 3
        methods[f"m{prior}center+baseline"] = (r + e + ranks((d2 - radius[None]).min(1).values)) / 3
    # Estimate reliability by using fewer absolute-distance votes on smaller classes.
    weight = counts[pred] / (counts[pred] + 128)
    m = ranks(base_scores["maha"])
    methods["weighted+baseline"] = (r + e + weight*m) / (2 + weight)
    methods["trimmed+baseline"] = (r + e + torch.minimum(m,base)) / 3
    methods["small+baseline"] = (2*r + 2*e + m) / 5
    for name, score in methods.items():
        assert torch.isfinite(score).all()
        cutoff = torch.quantile(score[:n], 0.92).item()
        val = score[n:].numpy()
        reject = val > cutoff
        k, u = ku(y, np.where(reject, C.UNK, labels), classes)
        balanced = balanced_proxy(y, np.where(reject, C.UNK, labels), classes)
        # Diagnostic only. Do not feed an evaluation quantile into deployment.
        matched_recall = (val[unk] > np.quantile(val[~unk], 0.88)).mean()
        yield dict(arm=arm, pair="%d_%d" % pair, method=name, cutoff=cutoff,
                   K=k, U=u, score=k*u, auroc=roc_auc_score(unk, val),
                   rare_fr=reject[rare].mean(), common_fr=reject[~unk & ~rare].mean(),
                   recall=reject[unk].mean(), balanced=balanced, recall88=matched_recall)


def main():
    rows = []
    for arm, tag in {"S6":"cx_s6_ce_192_e80_std_s0", "S4":"s4_oe_std_s0"}.items():
        for pair in [(0,8), (1,9), (5,12), (6,13), (2,3), (4,7), (10,11)]:
            path = ROOT / "results" / f"{tag}_{pair[0]}_{pair[1]}.npz"
            rows.extend(score_fold(path, arm, pair))
    df = pd.DataFrame(rows)
    ctrl = df[df.method == "baseline"].set_index(["arm", "pair"]).score
    df["delta"] = df.score - df.join(ctrl.rename("ref"), on=["arm","pair"]).ref
    df["win"] = df.delta > 0
    df.to_csv(HERE / "folds.csv", index=False)
    result = df.groupby(["arm","method"]).agg(score=("score","mean"), worst=("score","min"),
              delta=("delta","mean"), wins=("win","sum"), K=("K","mean"), U=("U","mean"),
              auroc=("auroc","mean"), rare=("rare_fr","mean"),common=("common_fr","mean"),
              recall=("recall","mean"), balanced=("balanced","mean"),
              recall88=("recall88","mean")).sort_values(["arm","score"],ascending=False)
    result.to_csv(HERE / "summary.csv")
    print(result.to_string(float_format=lambda v: f"{v:.5f}"))


if __name__ == "__main__":
    main()
