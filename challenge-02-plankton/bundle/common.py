"""Shared model, preprocessing and novelty scoring for train.py / predict.py.

Self-contained: torch, numpy, pandas, pillow, safetensors only. No pretrained
files, no network access.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

UNK = 14
N_CLS = 14
PARAM_LIMIT = 5_000_000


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
    """ArcFace: scaled cosine logits; additive angular margin m on the true class while training.
    target -1 marks synthetic outliers (no margin)."""

    def __init__(self, d, n, s=16.0, m=0.2):
        super().__init__()
        self.w = nn.Parameter(torch.randn(n, d) * 0.01)
        self.s, self.m = s, m
        self.target = None

    def forward(self, f):
        cos = F.normalize(f.float(), dim=1) @ F.normalize(self.w.float(), dim=1).T
        if self.training and self.target is not None:
            theta = torch.acos(cos.clamp(-1 + 1e-6, 1 - 1e-6))
            onehot = self.target[:, None] == torch.arange(cos.shape[1], device=cos.device)
            cos = torch.where(onehot, torch.cos(theta + self.m), cos)
        return self.s * cos


class CACHead(nn.Module):
    """Class Anchor Clustering: linear map to C dims, fixed anchors alpha*I. Returns -distances."""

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
    def __init__(self, n_cls=N_CLS, widths=(32, 64, 128, 256), blocks=(2, 2, 2, 2), head="linear", gem=False):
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
        self.head = {"cosine": lambda: CosineHead(cin, n_cls), "arcface": lambda: ArcHead(cin, n_cls),
                     "cac": lambda: CACHead(cin, n_cls), "linear": lambda: nn.Linear(cin, n_cls)}[head]()
        self.pool = GeM() if gem else None

    def forward(self, x):
        f = self.layers(self.stem(x))
        f = self.pool(f) if self.pool is not None else F.adaptive_avg_pool2d(f, 1).flatten(1)
        return f, self.head(f)


HEADS = {"ce": "linear", "logitnorm": "linear", "cosine": "cosine", "arcface": "arcface", "cac": "cac"}


def make_net(cfg):
    """Network for a config; same function in train.py and predict.py."""
    return ResNet(widths=tuple(cfg["widths"]), blocks=tuple(cfg["blocks"]),
                  head=HEADS[cfg.get("loss", "ce")], gem=cfg.get("gem", False))


def count_tensors(tensors):
    return sum(t.numel() for t in tensors)


def prep(cfg):
    """Input options stored in the config: centre crop (0 = none) and per-image background subtraction."""
    return dict(crop=int(cfg.get("crop", 0)), bgsub=bool(cfg.get("bgsub", False)))


def to_input(x_uint8, size, crop=0, bgsub=False):
    """uint8 B,H,W -> float B,1,size,size. crop: keep the central crop x crop pixels first (fixed window,
    so absolute object size is preserved). bgsub: subtract each image's own median grey level."""
    x = x_uint8.float().div(255)[:, None]
    if crop and crop < x.shape[-1]:
        i, j = (x.shape[-2] - crop) // 2, (x.shape[-1] - crop) // 2
        x = x[..., i:i + crop, j:j + crop]
    if x.shape[-1] != size:
        x = F.interpolate(x, size=(size, size), mode="bilinear", antialias=True)
    if bgsub:
        return (x - x.flatten(1).median(1).values.view(-1, 1, 1, 1)) / 0.25
    return (x - 0.5) / 0.25


def augment(x):
    B, dev = x.shape[0], x.device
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


def tta_views(x):
    """x: 1,1,H,W -> 8,1,H,W dihedral views of ONE image."""
    views = []
    for flip in (False, True):
        xf = x.flip(-1) if flip else x
        for k in range(4):
            views.append(torch.rot90(xf, k, dims=(-2, -1)))
    return torch.cat(views)


@torch.no_grad()
def embed_one(net, img_uint8, size, dev, crop=0, bgsub=False):
    """Features and logits of a single image (mean over its 8 TTA views), fp32."""
    x = to_input(torch.tensor(np.array(img_uint8, copy=True), device=dev)[None], size, crop, bgsub)
    f, lg = net(tta_views(x))
    return f.mean(0), lg.mean(0)


# ------------------------------------------------------------- novelty scores
def ledoit_wolf_precision(xc):
    """Ledoit-Wolf shrunk covariance of centred data xc (N,D) -> precision (D,D), float64 math."""
    x = xc.double()
    n, d = x.shape
    s = x.T @ x / n
    mu = torch.trace(s) / d
    delta = ((s - mu * torch.eye(d, dtype=s.dtype, device=s.device)) ** 2).sum() / d
    x2 = x ** 2
    beta = ((x2.T @ x2) / n - s ** 2).sum() / (d * n)
    beta = torch.minimum(beta, delta)
    shrink = beta / delta
    cov = (1 - shrink) * s + shrink * mu * torch.eye(d, dtype=s.dtype, device=s.device)
    return torch.linalg.inv(cov).float()


def fit_stats(feats, labels):
    """Gaussian statistics on L2-normalised training features (all small tensors)."""
    z = F.normalize(feats, dim=1)
    means = torch.stack([z[labels == c].mean(0) for c in range(N_CLS)])
    prec = ledoit_wolf_precision(z - means[labels])
    gmean = z.mean(0)
    gprec = ledoit_wolf_precision(z - gmean)
    return {"stat_means": means, "stat_prec": prec, "stat_gmean": gmean, "stat_gprec": gprec}


def raw_scores(feat, logit, st):
    """All novelty scores for a batch (higher = more unknown). feat (B,D), logit (B,C)."""
    z = F.normalize(feat, dim=1)
    p = torch.softmax(logit, 1)
    out = {
        "msp": -p.max(1).values,
        "maxlogit": -logit.max(1).values,
        "energy": -torch.logsumexp(logit, 1),
        "entropy": -(p * torch.log(p + 1e-12)).sum(1),
    }
    dz = z[:, None, :] - st["stat_means"][None]  # B,C,D
    d_cls = torch.einsum("bcd,de,bce->bc", dz, st["stat_prec"], dz)
    dg = z - st["stat_gmean"]
    d_bg = torch.einsum("bd,de,be->b", dg, st["stat_gprec"], dg)
    out["maha"] = d_cls.min(1).values
    out["rel_maha"] = (d_cls - d_bg[:, None]).min(1).values
    out["ncm_cos"] = -(z @ F.normalize(st["stat_means"], dim=1).T).max(1).values
    # CAC scores (meaningful when logits are -distances to anchors)
    d = -logit.float()
    out["cac_gamma"] = (d * (1 - torch.softmax(-d, 1))).min(1).values
    out["cac_mind"] = d.min(1).values
    return out


def method_score(feat, logit, st, method, ref=None):
    """Score for the chosen method. Combined methods 'a+b' average p-values against
    the training reference scores ref[part] (sorted 1-D tensors)."""
    rs = raw_scores(feat, logit, st)
    if "+" not in method:
        return rs[method]
    parts = method.split("+")
    ps = [torch.searchsorted(ref[p], rs[p].contiguous()).float() / len(ref[p]) for p in parts]
    return torch.stack(ps).mean(0)
