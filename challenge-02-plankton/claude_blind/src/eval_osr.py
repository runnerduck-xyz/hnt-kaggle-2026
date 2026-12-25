"""Evaluate simulated open-set runs: K (macro F1 known), U (F1 unknown), K*U.
Unknown share pi is simulated by re-weighting held-out-class samples.
Threshold is parameterised by q = fraction of KNOWN validation images rejected."""
import argparse
import json

import numpy as np


def softmax(l):
    e = np.exp(l - l.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def scores(logits, kind):
    if kind == "msp":
        return softmax(logits).max(1)
    if kind == "mls":
        return logits.max(1)
    if kind == "energy":
        m = logits.max(1, keepdims=True)
        return (m + np.log(np.exp(logits - m).sum(1, keepdims=True)))[:, 0]
    raise ValueError(kind)


def auroc(s_known, s_unk):
    s = np.concatenate([s_known, s_unk]); lab = np.r_[np.ones(len(s_known)), np.zeros(len(s_unk))]
    o = np.argsort(s); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    n1, n0 = len(s_known), len(s_unk)
    return (r[lab == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def f1s(true, pred, wts, labels):
    out = []
    for c in labels:
        tp = wts[(true == c) & (pred == c)].sum(); fp = wts[(true != c) & (pred == c)].sum()
        fn = wts[(true == c) & (pred != c)].sum()
        out.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return np.array(out)


def evaluate(logits, y, is_unk, known_classes, kind, q, pi, s=None):
    kc = np.asarray(known_classes)
    s = scores(logits, kind) if s is None else s
    thr = np.quantile(s[~is_unk], q) if q > 0 else -np.inf
    pred = kc[logits.argmax(1)].copy()
    pred[s < thr] = 14
    true = np.where(is_unk, 14, y)
    nk, nu = (~is_unk).sum(), is_unk.sum()
    wu = pi / (1 - pi) * nk / nu  # weight per unknown sample
    wts = np.where(is_unk, wu, 1.0)
    K = f1s(true, pred, wts, kc).mean()
    U = f1s(true, pred, wts, [14])[0]
    return K, U, thr


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--kinds", default="msp,mls,energy,cos")
    a = p.parse_args()
    qs = np.round(np.arange(0.0, 0.51, 0.01), 2)
    pis = [0.2, 0.3, 0.4]
    res = {}
    for kind in a.kinds.split(","):
        tab = np.zeros((len(a.runs), len(pis), len(qs), 2))
        aucs = []
        for r, run in enumerate(a.runs):
            if kind == "cos":  # max cosine to class-mean prototypes (from protos.py)
                z = np.load(f"{run}/val_cos.npz"); s = z["cos"]
            else:
                z = np.load(f"{run}/val_logits.npz"); s = None
            lg, y, iu, kc = z["logits"], z["y"], z["is_unk"], z["known_classes"]
            s = scores(lg, kind) if s is None else s
            aucs.append(auroc(s[~iu], s[iu]))
            for i, pi in enumerate(pis):
                for j, q in enumerate(qs):
                    tab[r, i, j] = evaluate(lg, y, iu, kc, kind, q, pi, s)[:2]
        ku = tab[..., 0] * tab[..., 1]
        print(f"== {kind}: AUROC per run {np.round(aucs, 4)}")
        for i, pi in enumerate(pis):
            m = ku[:, i].mean(0); j = m.argmax()
            print(f"  pi={pi}: best q={qs[j]:.2f}  KxU={m[j]:.4f}  K={tab[:, i, j, 0].mean():.4f} U={tab[:, i, j, 1].mean():.4f}"
                  f"  per-run KxU={np.round(ku[:, i, j], 4)}")
        avg = ku.mean((0, 1)); j = avg.argmax()
        print(f"  averaged over pi: best q={qs[j]:.2f} meanKxU={avg[j]:.4f}; curve q->KxU(pi=.3): "
              + " ".join(f"{qs[k]:.2f}:{ku[:, 1, k].mean():.3f}" for k in range(0, len(qs), 2)))
        res[kind] = dict(auroc=[float(v) for v in aucs], best_q=float(qs[j]),
                         KxU_pi=[float(ku[:, i, j].mean()) for i in range(len(pis))],
                         K_pi=[float(tab[:, i, j, 0].mean()) for i in range(len(pis))],
                         U_pi=[float(tab[:, i, j, 1].mean()) for i in range(len(pis))])
        # closed-set accuracy on known val
        accs = []
        for run in a.runs:
            z = np.load(f"{run}/val_logits.npz"); iu = z["is_unk"]
            accs.append((z["known_classes"][z["logits"][~iu].argmax(1)] == z["y"][~iu]).mean())
        res[kind]["closed_acc"] = [float(v) for v in accs]
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
