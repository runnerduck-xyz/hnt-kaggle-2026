"""From-scratch open-set bench (rules: no pretrained weights, <= 5M params).

Protocol matches src/openset_eval.py: same holdout pairs, 75/25 stratified known
split with the same seed, same unknown share, same q-quantile threshold policy.
For each split a small ResNet is trained from random init on the known classes;
every scorer in openset_eval.Scorers is then applied to its TTA-averaged
features and logits.

Usage:
  python src/scratch_eval.py --loss ce --epochs 60 --run s1_ce
  python src/scratch_eval.py --loss logitnorm --run s2_logitnorm
  python src/scratch_eval.py --loss cosine --run s3_cosine
  python src/scratch_eval.py --loss ce --oe 0.5 --run s4_oe
  python src/scratch_eval.py ... --holdouts fresh --seed 1     # confirmation splits
"""
import argparse
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.model_selection import train_test_split

import openset_eval as oe

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RES = ROOT / "results"

# fresh pairs for confirming the chosen quantile: no pair repeats a standard one
FRESH_HOLDOUTS = [(0, 9), (1, 12), (5, 13), (6, 8), (2, 4), (3, 10), (7, 11)]


# ---------------------------------------------------------------- model
class Block(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm2d(cout)
        self.sc = None
        if stride != 1 or cin != cout:
            self.sc = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        o = F.relu(self.b1(self.c1(x)))
        o = self.b2(self.c2(o))
        return F.relu(o + (x if self.sc is None else self.sc(x)))


class CosineHead(nn.Module):
    def __init__(self, d, n, s=16.0):
        super().__init__()
        self.w = nn.Parameter(torch.randn(n, d) * 0.01)
        self.s = s

    def forward(self, f):
        return self.s * F.normalize(f, dim=1) @ F.normalize(self.w, dim=1).T


class ArcHead(nn.Module):
    """ArcFace: scaled cosine logits; additive angular margin m on the true class during training."""

    def __init__(self, d, n, s=16.0, m=0.2):
        super().__init__()
        self.w = nn.Parameter(torch.randn(n, d) * 0.01)
        self.s, self.m = s, m
        self.target = None  # set to labels for the training forward pass

    def forward(self, f):
        cos = F.normalize(f.float(), dim=1) @ F.normalize(self.w.float(), dim=1).T
        if self.training and self.target is not None:
            theta = torch.acos(cos.clamp(-1 + 1e-6, 1 - 1e-6))
            # target -1 marks synthetic outliers: no margin applied
            onehot = self.target[:, None] == torch.arange(cos.shape[1], device=cos.device)
            cos = torch.where(onehot, torch.cos(theta + self.m), cos)
        return self.s * cos


class CACHead(nn.Module):
    """Class Anchor Clustering (Miller et al. 2021): linear map to C-dim space, fixed anchors 10*I.
    Returns -distance to each anchor, so argmax is the predicted class and softmax(-d) is defined."""

    def __init__(self, d, n, alpha=10.0):
        super().__init__()
        self.lin = nn.Linear(d, n)
        self.register_buffer("anchors", alpha * torch.eye(n))

    def forward(self, f):
        return -torch.cdist(self.lin(f).float(), self.anchors)


class GeM(nn.Module):
    def __init__(self, p=3.0):
        super().__init__()
        self.p = nn.Parameter(torch.tensor(p))

    def forward(self, x):
        return x.float().clamp(min=1e-6).pow(self.p).mean((-2, -1)).pow(1.0 / self.p)


class ResNet(nn.Module):
    """ResNet-18 layout at half width on 1-channel input: ~2.8M params."""

    def __init__(self, n_cls, widths=(32, 64, 128, 256), blocks=(2, 2, 2, 2), cosine=False,
                 head="linear", gem=False):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(1, widths[0], 3, 2, 1, bias=False),
                                  nn.BatchNorm2d(widths[0]), nn.ReLU(inplace=True))
        layers, cin = [], widths[0]
        for i, (w, b) in enumerate(zip(widths, blocks)):
            for j in range(b):
                layers.append(Block(cin, w, 2 if (j == 0 and i > 0) else 1))
                cin = w
        self.layers = nn.Sequential(*layers)
        self.dim = cin
        if cosine:
            head = "cosine"
        self.head = {"cosine": lambda: CosineHead(cin, n_cls), "arcface": lambda: ArcHead(cin, n_cls),
                     "cac": lambda: CACHead(cin, n_cls), "linear": lambda: nn.Linear(cin, n_cls)}[head]()
        self.pool = GeM() if gem else None

    def forward(self, x):
        f = self.layers(self.stem(x))
        f = self.pool(f) if self.pool is not None else F.adaptive_avg_pool2d(f, 1).flatten(1)
        return f, self.head(f)


def n_params(m):
    return sum(p.numel() for p in m.parameters()) + sum(b.numel() for b in m.buffers())


# ---------------------------------------------------------------- data
def load_train():
    tr = pd.read_csv(DATA / "train.csv")
    imgs = np.stack([np.asarray(Image.open(DATA / "train" / f"{i}.png").convert("L")) for i in tr.id])
    return imgs, tr.label.values


CROP, BGSUB = 0, False  # set from --crop/--bgsub in main(); same semantics as bundle/common.py to_input


def to_input(x_uint8, size):
    """uint8 B,H,W (on GPU) -> float B,1,size,size, standardised per image set.
    Optional central crop and per-image median subtraction mirror bundle/common.py exactly."""
    x = x_uint8.float().div(255)[:, None]
    if CROP and CROP < x.shape[-1]:
        i, j = (x.shape[-2] - CROP) // 2, (x.shape[-1] - CROP) // 2
        x = x[..., i:i + CROP, j:j + CROP]
    if x.shape[-1] != size:
        x = F.interpolate(x, size=(size, size), mode="bilinear", antialias=True)
    if BGSUB:
        return (x - x.flatten(1).median(1).values.view(-1, 1, 1, 1)) / 0.25
    return (x - 0.5) / 0.25


def augment(x):
    """Per-sample random rotation (any angle), flip, scale, shift; brightness/contrast."""
    B = x.shape[0]
    dev = x.device
    ang = torch.rand(B, device=dev) * 2 * math.pi
    sc = torch.empty(B, device=dev).uniform_(0.85, 1.15)
    flip = torch.where(torch.rand(B, device=dev) < 0.5, -1.0, 1.0)
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.zeros(B, 2, 3, device=dev)
    theta[:, 0, 0], theta[:, 0, 1] = cos * flip, -sin
    theta[:, 1, 0], theta[:, 1, 1] = sin * flip, cos
    theta[:, :, 2] = torch.empty(B, 2, device=dev).uniform_(-0.1, 0.1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)
    a = torch.empty(B, 1, 1, 1, device=dev).uniform_(0.8, 1.2)
    b = torch.empty(B, 1, 1, 1, device=dev).uniform_(-0.2, 0.2)
    return x * a + b


def synth_outliers(x, y):
    """Cross-class CutMix: paste a large patch of a different-class image. x already augmented."""
    B, _, H, W = x.shape
    perm = torch.randperm(B, device=x.device)
    keep = y != y[perm]
    x1, x2 = x[keep], x[perm][keep]
    if len(x1) == 0:
        return x1
    r = math.sqrt(np.random.uniform(0.3, 0.6))
    h, w = int(H * r), int(W * r)
    i, j = np.random.randint(0, H - h + 1), np.random.randint(0, W - w + 1)
    out = x1.clone()
    out[:, :, i:i + h, j:j + w] = x2[:, :, i:i + h, j:j + w]
    return out


# ---------------------------------------------------------------- training
def loss_fn(kind, logits, y, w, tau=0.04, ls=0.0, cac_lambda=0.1):
    if kind == "logitnorm":
        n = logits.norm(dim=1, keepdim=True) + 1e-7
        logits = logits / (n * tau)
    if kind == "cac":
        # logits are -distances: CE on -d (tuplet term) + lambda * distance to the true anchor
        d_true = -logits.gather(1, y[:, None]).squeeze(1)
        return F.cross_entropy(logits, y, weight=w) + cac_lambda * d_true.mean()
    return F.cross_entropy(logits, y, weight=w, label_smoothing=ls)


HEADS = {"ce": "linear", "logitnorm": "linear", "cosine": "cosine", "arcface": "arcface", "cac": "cac"}


def make_net(n_cls, a):
    return ResNet(n_cls, widths=tuple(a.widths), head=HEADS[a.loss], gem=a.gem)


def cac_scores(l):
    """CAC rejection scores from -distance logits (higher = more unknown)."""
    d = torch.tensor(-l)
    gamma = d * (1 - torch.softmax(-d, 1))
    return {"cac_gamma": gamma.min(1).values.numpy(), "cac_mind": d.min(1).values.numpy()}


def train(imgs, y, n_cls, a, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = "cuda"
    net = make_net(n_cls, a).to(dev).to(memory_format=torch.channels_last)
    ema = None
    if a.ema > 0:
        ema = make_net(n_cls, a).to(dev).to(memory_format=torch.channels_last)
        ema.load_state_dict(net.state_dict())
        for p in ema.parameters():
            p.requires_grad_(False)
    cnt = np.bincount(y, minlength=n_cls)
    w = torch.tensor(cnt.sum() / (n_cls * np.maximum(cnt, 1)), dtype=torch.float32, device=dev)
    X = torch.tensor(imgs, device=dev)
    Y = torch.tensor(y, device=dev)
    steps_per = int(np.ceil(len(Y) / a.bs))
    opt = torch.optim.SGD(net.parameters(), lr=a.lr, momentum=0.9, weight_decay=5e-4, nesterov=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * steps_per,
                                                pct_start=0.15)
    scaler = torch.amp.GradScaler()
    net.train()
    t0 = time.time()
    for ep in range(a.epochs):
        perm = torch.randperm(len(Y), device=dev)
        tot = 0.0
        for s in range(0, len(Y), a.bs):
            idx = perm[s:s + a.bs]
            x = augment(to_input(X[idx], a.size)).contiguous(memory_format=torch.channels_last)
            yy = Y[idx]
            if a.loss == "arcface":
                net.head.target = yy
            with torch.autocast("cuda", dtype=torch.float16):
                if a.oe > 0:
                    xo = synth_outliers(x, yy)
                    if a.loss == "arcface":
                        net.head.target = torch.cat([yy, yy.new_full((len(xo),), -1)])
                    # CAC: uniform softmax(-d) means equidistant from every anchor
                    _, lg_all = net(torch.cat([x, xo]))
                    lg, lgo = lg_all[:len(x)].float(), lg_all[len(x):].float()
                    l = loss_fn(a.loss, lg, yy, w, ls=a.ls)
                    if len(lgo):
                        l = l + a.oe * (-F.log_softmax(lgo, 1).mean(1)).mean()  # CE to uniform
                else:
                    _, lg = net(x)
                    l = loss_fn(a.loss, lg.float(), yy, w, ls=a.ls)
            opt.zero_grad(set_to_none=True)
            scaler.scale(l).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            if ema is not None:
                with torch.no_grad():
                    for pe, pn in zip(ema.parameters(), net.parameters()):
                        pe.mul_(a.ema).add_(pn.detach(), alpha=1 - a.ema)
                    for be, bn in zip(ema.buffers(), net.buffers()):
                        be.copy_(bn)
            tot += l.item() * len(idx)
        if (ep + 1) % 10 == 0 or ep == 0:
            print(f"    epoch {ep + 1}/{a.epochs} loss {tot / len(Y):.4f} ({time.time() - t0:.0f}s)", flush=True)
    out = ema if ema is not None else net
    out.eval()
    return out


@torch.no_grad()
def embed(net, imgs, size, bs=256):
    """8-way dihedral TTA, each image processed independently."""
    feats, logits = [], []
    for s in range(0, len(imgs), bs):
        x = to_input(torch.tensor(imgs[s:s + bs], device="cuda"), size)
        fa, la = 0, 0
        for flip in (False, True):
            xf = x.flip(-1) if flip else x
            for k in range(4):
                xr = torch.rot90(xf, k, dims=(-2, -1)).contiguous(memory_format=torch.channels_last)
                with torch.autocast("cuda", dtype=torch.float16):
                    f, lg = net(xr)
                fa, la = fa + f.float(), la + lg.float()
        feats.append((fa / 8).cpu().numpy())
        logits.append((la / 8).cpu().numpy())
    return np.concatenate(feats), np.concatenate(logits)


class NetScorers(oe.Scorers):
    """openset_eval scorers, but logits come from the trained network."""

    def __init__(self, x_fit, y_fit, lookup):
        super().__init__(x_fit, y_fit)
        self.logits = lambda z: lookup[z.ctypes.data]


# ---------------------------------------------------------------- bench
def main(a):
    global CROP, BGSUB
    CROP, BGSUB = a.crop, a.bgsub
    RES.mkdir(exist_ok=True)
    imgs, y = load_train()
    holdouts = oe.HOLDOUTS if a.holdouts == "std" else FRESH_HOLDOUTS
    rng = np.random.default_rng(a.seed)
    rows = []
    tag = f"{a.run}_{a.holdouts}_s{a.seed}"
    print(f"{tag}: params {n_params(make_net(14, a)):,}", flush=True)
    for hold in holdouts[:a.splits]:
        known = ~np.isin(y, hold)
        ik, yk = imgs[known], y[known]
        iu = imgs[~known]
        fit_idx, val_idx = train_test_split(np.arange(len(yk)), test_size=0.25, stratify=yk,
                                            random_state=a.seed)
        n_unk = int(round(len(val_idx) * oe.UNK_FRACTION / (1 - oe.UNK_FRACTION)))
        iu = iu[rng.choice(len(iu), min(n_unk, len(iu)), replace=False)]
        cls = np.unique(yk)
        remap = {c: i for i, c in enumerate(cls)}
        print(f"  holdout {hold}", flush=True)
        net = train(ik[fit_idx], np.array([remap[c] for c in yk[fit_idx]]), len(cls), a, a.seed)
        f_fit, l_fit = embed(net, ik[fit_idx], a.size)
        f_eval, l_eval = embed(net, np.concatenate([ik[val_idx], iu]), a.size)
        del net
        torch.cuda.empty_cache()
        f_fit, f_eval = np.ascontiguousarray(f_fit), np.ascontiguousarray(f_eval)
        sc = NetScorers(f_fit, yk[fit_idx], {f_fit.ctypes.data: l_fit, f_eval.ctypes.data: l_eval})
        y_eval = np.concatenate([yk[val_idx], np.full(len(iu), oe.UNK)])
        is_unk = y_eval == oe.UNK
        pred_known = sc.predict(f_eval)
        closed_acc = (pred_known[~is_unk] == y_eval[~is_unk]).mean()
        scores = sc.score(f_eval)
        if a.loss == "cac":
            scores.update(cac_scores(l_eval))
        print(f"    closed-set acc {closed_acc:.3f}; AUROC entropy "
              f"{oe.roc_auc_score(is_unk, scores['entropy']):.3f}", flush=True)
        for meth, s in scores.items():
            rows += oe.score_rows(tag, meth, hold, s, is_unk, y_eval, pred_known, list(cls), closed_acc)
        np.savez(RES / f"{tag}_{hold[0]}_{hold[1]}.npz", f_fit=f_fit, l_fit=l_fit, f_eval=f_eval,
                 l_eval=l_eval, y_fit=yk[fit_idx], y_eval=y_eval)
    df = pd.DataFrame(rows)
    df.to_csv(RES / f"raw_{tag}.csv", index=False)
    pd.set_option("display.width", 200)
    print(oe.summarise(df).to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="distinct run name")
    ap.add_argument("--loss", default="ce", choices=["ce", "logitnorm", "cosine", "arcface", "cac"])
    ap.add_argument("--gem", action="store_true", help="GeM pooling instead of average pooling")
    ap.add_argument("--oe", type=float, default=0.0, help="weight of synthetic-outlier loss")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--splits", type=int, default=7)
    ap.add_argument("--holdouts", default="std", choices=["std", "fresh"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ls", type=float, default=0.0, help="label smoothing")
    ap.add_argument("--ema", type=float, default=0.0, help="EMA decay per step, e.g. 0.999")
    ap.add_argument("--widths", type=int, nargs=4, default=[32, 64, 128, 256])
    ap.add_argument("--crop", type=int, default=0, help="central crop in pixels before resize (0 = none)")
    ap.add_argument("--bgsub", action="store_true", help="subtract each image's own median grey level")
    main(ap.parse_args())
