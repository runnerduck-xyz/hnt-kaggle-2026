"""Open-set test bench on frozen features.

Simulates the competition on training data: in each split two known classes are
hidden and play the role of "unknown" (label 14). A classifier is fitted on the
remaining classes, every novelty scorer ranks the evaluation images, and we
measure Score = K x U exactly as the competition does.

Threshold policy (what we can actually use on the real test set): flag as
unknown every image whose novelty score is above the q-quantile of the scores
of held-out KNOWN images. q is one global number picked to maximise the mean
score over all splits. We also report AUROC (threshold-free) and the oracle
score (best threshold per split, an upper bound).

Usage: python src/openset_eval.py dinov2_s dinov2_b dinov2_s+clip_b16 ...
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.covariance import LedoitWolf
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
FEATS = ROOT / "feats"
UNK = 14

# every class is hidden exactly once; big classes paired with small ones
HOLDOUTS = [(0, 8), (1, 9), (5, 12), (6, 13), (2, 3), (4, 7), (10, 11)]
UNK_FRACTION = 0.25  # share of unknowns in each simulated eval set
QUANTILES = np.round(np.arange(0.70, 0.995, 0.01), 3)


def load(name):
    """name may be 'a+b' to concatenate several backbones (each L2-normalised)."""
    parts = [np.load(FEATS / f"{n}.npz", allow_pickle=True) for n in name.split("+")]
    norm = lambda a: a / np.linalg.norm(a, axis=1, keepdims=True)
    tr = np.concatenate([norm(p["train"]) for p in parts], 1)
    te = np.concatenate([norm(p["test"]) for p in parts], 1)
    return tr.astype(np.float32), te.astype(np.float32), parts[0]["train_labels"]


def l2(a):
    return a / np.linalg.norm(a, axis=1, keepdims=True)


def fit_logreg(x, y, n_cls, wd=1e-3, epochs=300):
    """Full-batch softmax regression on GPU (L-BFGS). Returns a logits function."""
    dev = "cuda"
    mu, sd = x.mean(0), x.std(0) + 1e-6
    X = torch.tensor((x - mu) / sd, device=dev)
    Y = torch.tensor(y, device=dev)
    lin = torch.nn.Linear(X.shape[1], n_cls).to(dev)
    # class-balanced weights: macro F1 cares about the rare classes
    cnt = torch.bincount(Y, minlength=n_cls).float()
    w = (cnt.sum() / (n_cls * cnt.clamp(min=1)))
    opt = torch.optim.LBFGS(lin.parameters(), lr=1, max_iter=epochs, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(lin(X), Y, weight=w) + wd * lin.weight.pow(2).sum()
        loss.backward()
        return loss

    opt.step(closure)

    @torch.no_grad()
    def logits(z):
        return lin(torch.tensor((z - mu) / sd, device=dev)).cpu().numpy()

    return logits


class Scorers:
    """Fits on known-class training features; .score(z) -> {method: novelty}, higher = more unknown."""

    def __init__(self, x, y):
        self.cls = np.unique(y)
        self.remap = {c: i for i, c in enumerate(self.cls)}
        yi = np.array([self.remap[c] for c in y])
        self.logits = fit_logreg(x, yi, len(self.cls))
        self.xn = l2(x)
        self.yi = yi
        # Gaussian models (on L2-normalised features, PCA-free with shrinkage)
        self.means = np.stack([self.xn[yi == i].mean(0) for i in range(len(self.cls))])
        centered = self.xn - self.means[yi]
        self.prec = LedoitWolf().fit(centered).precision_.astype(np.float32)
        self.gmean = self.xn.mean(0)
        self.gprec = LedoitWolf().fit(self.xn - self.gmean).precision_.astype(np.float32)
        # per-class kNN radius: typical k-th neighbour distance inside each class
        self.k = 5
        self.class_rad = np.ones(len(self.cls), np.float32)
        for i in range(len(self.cls)):
            xi = torch.tensor(self.xn[yi == i], device="cuda")
            s = xi @ xi.T
            s.fill_diagonal_(-2)
            kk = min(self.k, len(xi) - 1)
            self.class_rad[i] = float(np.median(1 - s.topk(kk, dim=1).values[:, -1].cpu().numpy()))

    def predict(self, z):
        return self.cls[self.logits(z).argmax(1)]

    def score(self, z):
        out = {}
        lg = self.logits(z)
        lg_t = torch.tensor(lg)
        p = torch.softmax(lg_t, 1).numpy()
        out["msp"] = -p.max(1)
        out["maxlogit"] = -lg.max(1)
        out["energy"] = -torch.logsumexp(lg_t, 1).numpy()
        out["entropy"] = -(p * np.log(p + 1e-12)).sum(1)

        zn = l2(z)
        sim = torch.tensor(zn, device="cuda") @ torch.tensor(self.xn, device="cuda").T  # M,N
        top = sim.topk(50, dim=1)
        dist = (1 - top.values).cpu().numpy()
        for k in (1, 5, 10, 50):
            out[f"knn{k}"] = dist[:, k - 1]
        # class-normalised kNN: distance to k-th neighbour in each class / that class's radius
        yi_t = torch.tensor(self.yi, device="cuda")
        cls_norm = []
        for i in range(len(self.cls)):
            si = sim[:, yi_t == i]
            kk = min(self.k, si.shape[1])
            d = 1 - si.topk(kk, dim=1).values[:, -1]
            cls_norm.append((d / self.class_rad[i]).cpu().numpy())
        out["knn_clsnorm"] = np.min(np.stack(cls_norm, 1), 1)

        # cosine to class means
        out["ncm_cos"] = -(zn @ l2(self.means).T).max(1)
        # Mahalanobis (shared covariance) and relative Mahalanobis
        d_cls = np.stack([np.einsum("nd,dk,nk->n", zn - m, self.prec, zn - m) for m in self.means], 1)
        d_bg = np.einsum("nd,dk,nk->n", zn - self.gmean, self.gprec, zn - self.gmean)
        out["maha"] = d_cls.min(1)
        out["rel_maha"] = (d_cls - d_bg[:, None]).min(1)
        return out


def ku(y, p, known_labels):
    """Fast (K, U): macro F1 over known labels and F1 of the unknown label."""
    def f1(c):
        tp = np.sum((y == c) & (p == c))
        fp = np.sum((y != c) & (p == c))
        fn = np.sum((y == c) & (p != c))
        return 0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn)
    return np.mean([f1(c) for c in known_labels]), f1(UNK)


def evaluate(name, seed=0, verbose=True):
    x, _, y = load(name)
    rows = []
    rng = np.random.default_rng(seed)
    for hold in HOLDOUTS:
        known = ~np.isin(y, hold)
        xk, yk = x[known], y[known]
        xu = x[~known]
        fit_idx, val_idx = train_test_split(np.arange(len(yk)), test_size=0.25, stratify=yk, random_state=seed)
        n_unk = int(round(len(val_idx) * UNK_FRACTION / (1 - UNK_FRACTION)))
        xu = xu[rng.choice(len(xu), min(n_unk, len(xu)), replace=False)]

        sc = Scorers(xk[fit_idx], yk[fit_idx])
        x_eval = np.concatenate([xk[val_idx], xu])
        y_eval = np.concatenate([yk[val_idx], np.full(len(xu), UNK)])
        is_unk = y_eval == UNK
        pred_known = sc.predict(x_eval)
        known_labels = list(np.unique(yk))
        closed_acc = (pred_known[~is_unk] == y_eval[~is_unk]).mean()

        for meth, s in sc.score(x_eval).items():
            rows += score_rows(name, meth, hold, s, is_unk, y_eval, pred_known, known_labels, closed_acc)
        if verbose:
            print(f"  {name} holdout {hold}: closed-set acc {closed_acc:.3f}", flush=True)
    return pd.DataFrame(rows)


def score_rows(name, meth, hold, s, is_unk, y_eval, pred_known, known_labels, closed_acc):
    """One row per quantile q: K, U, K*U at threshold = q-quantile of known scores."""
    auroc = roc_auc_score(is_unk, s)
    s_known = s[~is_unk]
    best = 0  # oracle: best over a dense threshold sweep
    for thr in np.quantile(s, np.linspace(0.5, 0.99, 60)):
        K, U = ku(y_eval, np.where(s > thr, UNK, pred_known), known_labels)
        best = max(best, K * U)
    rows = []
    for q in QUANTILES:
        thr = np.quantile(s_known, q)
        K, U = ku(y_eval, np.where(s > thr, UNK, pred_known), known_labels)
        rows.append(dict(backbone=name, method=meth, holdout=str(hold), q=q, score=K * U, K=K, U=U,
                         auroc=auroc, oracle=best, closed_acc=closed_acc))
    return rows


def summarise(df):
    # mean over splits for every (backbone, method, q); then pick best q per (backbone, method)
    m = df.groupby(["backbone", "method", "q"]).agg(
        score=("score", "mean"), K=("K", "mean"), U=("U", "mean"), auroc=("auroc", "mean"),
        oracle=("oracle", "mean"), worst=("score", "min"), closed_acc=("closed_acc", "mean")).reset_index()
    best = m.loc[m.groupby(["backbone", "method"]).score.idxmax()]
    return best.sort_values("score", ascending=False)


if __name__ == "__main__":
    names = sys.argv[1:]
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    frames = []
    for n in names:
        f = out / f"raw_{n}.csv"
        if f.exists():
            frames.append(pd.read_csv(f))
            continue
        d = evaluate(n)
        d.to_csv(f, index=False)
        frames.append(d)
    table = summarise(pd.concat(frames))
    table.to_csv(out / "summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(table.head(40).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
