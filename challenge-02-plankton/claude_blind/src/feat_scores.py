"""Experiment: feature-space OOD scores (tied-covariance Mahalanobis, cosine-to-class-mean) on split runs.
Class statistics are fit on the run's own TRAINING images only."""
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from common import Net, dihedral_views, normalize, to_float
from eval_osr import auroc, evaluate, softmax

dev = torch.device("cuda")


@torch.no_grad()
def feats_logits(m, X, bs=100):
    fs, ls = [], []
    for i in range(0, len(X), bs):
        xb = normalize(to_float(torch.as_tensor(X[i:i + bs]).to(dev)))
        f_acc, l_acc = 0, 0
        for v in dihedral_views(xb):
            h = m.layers(m.stem(v))
            f = F.adaptive_avg_pool2d(h, 1).flatten(1)
            f_acc = f_acc + f; l_acc = l_acc + m.fc(f)
        fs.append((f_acc / 8).cpu()); ls.append((l_acc / 8).cpu())
    return torch.cat(fs).numpy(), torch.cat(ls).numpy()


for run in sys.argv[1:]:
    meta = json.load(open(os.path.join(run, "meta.json")))
    df = pd.read_csv("../../data/train.csv")
    z = np.load("../cache/train_128.npz", allow_pickle=True); idx = {k: i for i, k in enumerate(z["ids"])}
    X = z["X"][[idx[i] for i in df.id]]; y_all = df.label.values
    hold = [int(c) for c in meta["holdout_classes"].split(",") if c != ""]
    rng = np.random.RandomState(1234)
    is_unk = np.isin(y_all, hold); known_idx = np.nonzero(~is_unk)[0]; val_idx = []
    for c in np.unique(y_all[known_idx]):
        ii = rng.permutation(known_idx[y_all[known_idx] == c]); val_idx += ii[: int(round(len(ii) * meta["val_frac"]))].tolist()
    val_idx = np.array(sorted(val_idx)); tr_idx = np.setdiff1d(known_idx, val_idx)
    m = Net(len(meta["known_classes"])); m.load_state_dict(load_file(os.path.join(run, "model.safetensors")), strict=False)
    m = m.to(dev).eval()
    ftr, ltr = feats_logits(m, X[tr_idx])
    ev = np.concatenate([val_idx, np.nonzero(is_unk)[0]])
    fev, lev = feats_logits(m, X[ev])
    kc = np.array(meta["known_classes"]); cm = {c: i for i, c in enumerate(kc)}
    ytr = np.array([cm[c] for c in y_all[tr_idx]])
    mu = np.stack([ftr[ytr == c].mean(0) for c in range(len(kc))])
    cen = ftr - mu[ytr]; cov = cen.T @ cen / len(cen) + 1e-3 * np.eye(ftr.shape[1]) * np.trace(cen.T @ cen / len(cen)) / ftr.shape[1]
    P = np.linalg.inv(cov)
    d = np.stack([np.einsum("ij,jk,ik->i", fev - mu[c], P, fev - mu[c]) for c in range(len(kc))], 1)
    iu = is_unk[ev]; yev = y_all[ev]
    fn = fev / np.linalg.norm(fev, axis=1, keepdims=True); mn = mu / np.linalg.norm(mu, axis=1, keepdims=True)
    sc = {"msp": softmax(lev).max(1), "maha": -d.min(1), "cos": (fn @ mn.T).max(1), "fnorm": np.linalg.norm(fev, axis=1)}
    # combine: rank-average msp + maha
    def zs(v): return (v - v[~is_unk[ev]].mean()) / v[~is_unk[ev]].std()
    sc["z(msp)+z(cos)"] = zs(sc["msp"]) + zs(sc["cos"])
    sc["z(msp)+z(maha)"] = zs(sc["msp"]) + zs(sc["maha"])
    np.savez(os.path.join(run, "scores.npz"), lev=lev, yev=y_all[ev], iu=is_unk[ev], kc=kc, **{k.replace("(", "_").replace(")", "_").replace("+", "p"): v for k, v in sc.items()})
    print(run, "closed acc", (kc[lev[~iu].argmax(1)] == yev[~iu]).mean().round(4))
    for k, s in sc.items():
        # K x U at pi=0.3 using the given score (argmax of logits for class)
        best = 0
        for q in np.arange(0.05, 0.5, 0.01):
            thr = np.quantile(s[~iu], q); pred = kc[lev.argmax(1)].copy(); pred[s < thr] = 14
            true = np.where(iu, 14, yev); w = np.where(iu, 0.3 / 0.7 * (~iu).sum() / iu.sum(), 1.0)
            from eval_osr import f1s
            K = f1s(true, pred, w, kc).mean(); U = f1s(true, pred, w, [14])[0]
            if K * U > best: best, bq = K * U, q
        print(f"  {k:9s} AUROC {auroc(s[~iu], s[iu]):.4f}  best KxU(pi=.3) {best:.4f} at q={bq:.2f}")
