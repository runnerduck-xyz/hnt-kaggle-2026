"""Final model: K-fold fine-tune on all 14 known classes, predict the test set.

For every fold the model trained on 4/5 of the data scores its held-out fifth
(all known images) and the test set. A test image's novelty under one fold is
its empirical p-value: the share of held-out known scores below it. p-values
are averaged across folds, softmax probabilities too. An image is labelled 14
(unknown) when its mean p-value exceeds q.

Everything is saved to preds/<tag>.npz (all scorers), so `--method` and `--q`
can be changed afterwards with --rescore, without retraining.

Usage:
  python src/predict.py convnext_t22k --epochs 10 --method knn_clsnorm --q 0.85
  python src/predict.py convnext_t22k --epochs 10 --method entropy --q 0.85 --rescore
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import StratifiedKFold

import finetune_eval as fe

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PREDS = ROOT / "preds"
UNK = 14


def run_folds(backbone, loss, epochs, folds, seed=0):
    imgs, y = fe.load_all()
    te = pd.read_csv(DATA / "test.csv")
    timgs = np.stack([np.asarray(Image.open(DATA / "test" / f"{i}.png").convert("L")) for i in te.id])
    probs = np.zeros((len(te), 14))
    val_scores, test_scores = {}, {}
    skf = StratifiedKFold(folds, shuffle=True, random_state=seed)
    for f, (tr_idx, va_idx) in enumerate(skf.split(imgs, y)):
        print(f"fold {f + 1}/{folds}", flush=True)
        net = fe.train(backbone, imgs[tr_idx], y[tr_idx], 14, loss, epochs)
        f_fit, l_fit = fe.embed(net, imgs[tr_idx])
        f_val, l_val = fe.embed(net, imgs[va_idx])
        f_te, l_te = fe.embed(net, timgs)
        del net
        torch.cuda.empty_cache()
        f_fit, f_val, f_te = (np.ascontiguousarray(a) for a in (f_fit, f_val, f_te))
        sc = fe.FTScorers(f_fit, y[tr_idx], {f_fit.ctypes.data: l_fit, f_val.ctypes.data: l_val,
                                              f_te.ctypes.data: l_te})
        acc = (sc.predict(f_val) == y[va_idx]).mean()
        print(f"  fold acc {acc:.4f}", flush=True)
        probs += torch.softmax(torch.tensor(l_te), 1).numpy() / folds
        for m, s in sc.score(f_val).items():
            val_scores.setdefault(m, []).append(s)
        for m, s in sc.score(f_te).items():
            test_scores.setdefault(m, []).append(s)
    return te.id.values, probs, val_scores, test_scores


def pvalues(val_list, test_list):
    """Mean over folds of P(known score < test score)."""
    ps = [np.searchsorted(np.sort(v), t, side="left") / len(v) for v, t in zip(val_list, test_list)]
    return np.mean(ps, 0)


def write(tag, ids, probs, val_scores, test_scores, method, q):
    p = pvalues(val_scores[method], test_scores[method])
    label = np.where(p > q, UNK, probs.argmax(1))
    out = ROOT / f"submission_{tag}_{method}_q{q}.csv"
    pd.DataFrame({"id": ids, "label": label}).to_csv(out, index=False)
    # if every test image were known, mean(p > t) would be about (1 - t)
    for t in (0.8, 0.9, 0.95):
        excess = (p > t).mean() - (1 - t)
        print(f"  share with p>{t}: {(p > t).mean():.3f} (expected {1 - t:.2f} if no unknowns)"
              f" -> rough unknown share >= {excess / t:.3f}")
    print(f"  predicted unknown: {(label == UNK).mean():.3f}; written {out.name}")
    print("  label counts:", np.bincount(label, minlength=15).tolist())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("backbone")
    ap.add_argument("--loss", default="ce")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--method", default="knn_clsnorm")
    ap.add_argument("--q", type=float, default=0.85)
    ap.add_argument("--rescore", action="store_true")
    a = ap.parse_args()
    PREDS.mkdir(exist_ok=True)
    tag = f"{a.backbone}_{a.loss}_e{a.epochs}_f{a.folds}"
    f = PREDS / f"{tag}.npz"
    if a.rescore:
        d = np.load(f, allow_pickle=True)
        ids, probs = d["ids"], d["probs"]
        val_scores, test_scores = d["val_scores"].item(), d["test_scores"].item()
    else:
        ids, probs, val_scores, test_scores = run_folds(a.backbone, a.loss, a.epochs, a.folds)
        np.savez(f, ids=ids, probs=probs, val_scores=np.array(val_scores, dtype=object),
                 test_scores=np.array(test_scores, dtype=object))
    write(tag, ids, probs, val_scores, test_scores, a.method, a.q)
