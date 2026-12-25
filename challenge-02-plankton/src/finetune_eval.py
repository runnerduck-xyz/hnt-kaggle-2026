"""Fine-tune a backbone per fake-unknown split, then score every novelty method.

Same protocol as openset_eval.py (same holdouts, same 75/25 split, same
unknown fraction, same q-quantile threshold policy), but the features and
logits come from a network fine-tuned on the known classes of that split.

Usage: python src/finetune_eval.py <backbone> [--loss ce|cosine] [--epochs N] [--splits N]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.model_selection import train_test_split

import openset_eval as oe
from features import BACKBONES

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def load_all():
    tr = pd.read_csv(DATA / "train.csv")
    imgs = np.stack([np.asarray(Image.open(DATA / "train" / f"{i}.png").convert("L")) for i in tr.id])
    return imgs, tr.label.values


class CosineHead(nn.Module):
    """Normalised-weight classifier (scaled cosine logits): tighter class clusters."""

    def __init__(self, d, n, s=16.0):
        super().__init__()
        self.w = nn.Parameter(torch.randn(n, d) * 0.01)
        self.s = s

    def forward(self, f):
        return self.s * F.normalize(f, dim=1) @ F.normalize(self.w, dim=1).T


class Net(nn.Module):
    def __init__(self, name, n_cls, loss):
        super().__init__()
        mid, kw = BACKBONES[name]
        self.body = timm.create_model(mid, pretrained=True, num_classes=0, **kw)
        cfg = timm.data.resolve_data_config({}, model=self.body)
        self.register_buffer("mean", torch.tensor(cfg["mean"]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(cfg["std"]).view(1, 3, 1, 1))
        d = self.body.num_features
        self.head = CosineHead(d, n_cls) if loss == "cosine" else nn.Linear(d, n_cls)

    def prep(self, x_uint8):
        x = x_uint8.float().div(255)[:, None].repeat(1, 3, 1, 1)
        return (x - self.mean) / self.std

    def forward(self, x):
        f = self.body(x)
        return f, self.head(f)


def augment(x):
    """x: B,3,H,W normalised. Random dihedral transform, scale crop, contrast jitter."""
    B, _, H, W = x.shape
    k = np.random.randint(4)
    x = torch.rot90(x, k, dims=(-2, -1))
    if np.random.rand() < 0.5:
        x = x.flip(-1)
    # random resized crop (same scale for batch, cheap)
    s = np.random.uniform(0.75, 1.0)
    h = int(H * s)
    i, j = np.random.randint(0, H - h + 1), np.random.randint(0, W - h + 1)
    x = F.interpolate(x[:, :, i:i + h, j:j + h], size=(H, W), mode="bilinear", antialias=True)
    # per-sample brightness/contrast
    a = torch.empty(B, 1, 1, 1, device=x.device).uniform_(0.8, 1.2)
    b = torch.empty(B, 1, 1, 1, device=x.device).uniform_(-0.2, 0.2)
    return x * a + b


def train(name, imgs, y, n_cls, loss, epochs, bs=48, lr=1e-4):
    dev = "cuda"
    net = Net(name, n_cls, loss).to(dev)
    cnt = np.bincount(y, minlength=n_cls)
    w = torch.tensor(cnt.sum() / (n_cls * np.maximum(cnt, 1)), dtype=torch.float32, device=dev)
    opt = torch.optim.AdamW([
        {"params": net.body.parameters(), "lr": lr},
        {"params": net.head.parameters(), "lr": lr * 10},
    ], weight_decay=0.05)
    steps = epochs * int(np.ceil(len(y) / bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[lr, lr * 10], total_steps=steps, pct_start=0.1)
    scaler = torch.cuda.amp.GradScaler()
    X = torch.tensor(imgs)
    Y = torch.tensor(y)
    net.train()
    for ep in range(epochs):
        perm = torch.randperm(len(Y))
        tot = 0
        for s in range(0, len(Y), bs):
            idx = perm[s:s + bs]
            x = augment(net.prep(X[idx].to(dev)))
            with torch.autocast("cuda", dtype=torch.float16):
                _, lg = net(x)
                l = F.cross_entropy(lg.float(), Y[idx].to(dev), weight=w)
            opt.zero_grad(set_to_none=True)
            scaler.scale(l).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += l.item() * len(idx)
        print(f"    epoch {ep + 1}/{epochs} loss {tot / len(Y):.4f}", flush=True)
    net.eval()
    return net


@torch.no_grad()
def embed(net, imgs, bs=96):
    """8-orientation TTA; returns averaged features and averaged logits."""
    feats, logits = [], []
    for s in range(0, len(imgs), bs):
        x = net.prep(torch.tensor(imgs[s:s + bs]).cuda())
        fa, la = 0, 0
        for flip in (False, True):
            xf = x.flip(-1) if flip else x
            for k in range(4):
                with torch.autocast("cuda", dtype=torch.float16):
                    f, lg = net(torch.rot90(xf, k, dims=(-2, -1)))
                fa, la = fa + f.float(), la + lg.float()
        feats.append((fa / 8).cpu().numpy())
        logits.append((la / 8).cpu().numpy())
    return np.concatenate(feats), np.concatenate(logits)


class FTScorers(oe.Scorers):
    """Reuse every scorer from openset_eval but with the fine-tuned head's logits."""

    def __init__(self, x_fit, y_fit, lookup):
        self._lookup = lookup  # id(array) -> logits
        super().__init__(x_fit, y_fit)
        self.logits = lambda z: self._lookup[z.ctypes.data]


def evaluate(name, loss, epochs, n_splits, seed=0):
    imgs, y = load_all()
    rng = np.random.default_rng(seed)
    rows = []
    tag = f"ft_{name}_{loss}_e{epochs}"
    for hold in oe.HOLDOUTS[:n_splits]:
        known = ~np.isin(y, hold)
        ik, yk = imgs[known], y[known]
        iu = imgs[~known]
        fit_idx, val_idx = train_test_split(np.arange(len(yk)), test_size=0.25, stratify=yk, random_state=seed)
        n_unk = int(round(len(val_idx) * oe.UNK_FRACTION / (1 - oe.UNK_FRACTION)))
        iu = iu[rng.choice(len(iu), min(n_unk, len(iu)), replace=False)]

        cls = np.unique(yk)
        remap = {c: i for i, c in enumerate(cls)}
        print(f"  {tag} holdout {hold}", flush=True)
        net = train(name, ik[fit_idx], np.array([remap[c] for c in yk[fit_idx]]), len(cls), loss, epochs)

        f_fit, l_fit = embed(net, ik[fit_idx])
        x_eval_img = np.concatenate([ik[val_idx], iu])
        f_eval, l_eval = embed(net, x_eval_img)
        del net
        torch.cuda.empty_cache()

        f_fit = np.ascontiguousarray(f_fit)
        f_eval = np.ascontiguousarray(f_eval)
        sc = FTScorers(f_fit, yk[fit_idx], {f_fit.ctypes.data: l_fit, f_eval.ctypes.data: l_eval})
        y_eval = np.concatenate([yk[val_idx], np.full(len(iu), oe.UNK)])
        is_unk = y_eval == oe.UNK
        pred_known = sc.predict(f_eval)
        closed_acc = (pred_known[~is_unk] == y_eval[~is_unk]).mean()
        print(f"    closed-set acc {closed_acc:.3f}", flush=True)
        for meth, s in sc.score(f_eval).items():
            rows += oe.score_rows(tag, meth, hold, s, is_unk, y_eval, pred_known, list(cls), closed_acc)
        np.savez(ROOT / "results" / f"{tag}_{hold[0]}_{hold[1]}.npz", f_fit=f_fit, l_fit=l_fit,
                 f_eval=f_eval, l_eval=l_eval, y_fit=yk[fit_idx], y_eval=y_eval)
    return pd.DataFrame(rows), tag


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("backbone")
    ap.add_argument("--loss", default="ce")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--splits", type=int, default=7)
    a = ap.parse_args()
    df, tag = evaluate(a.backbone, a.loss, a.epochs, a.splits)
    df.to_csv(ROOT / "results" / f"raw_{tag}.csv", index=False)
    pd.set_option("display.width", 200)
    print(oe.summarise(df).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
