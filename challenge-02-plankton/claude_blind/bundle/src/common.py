"""Shared code: data loading, model, GPU augmentation, TTA inference.
Everything is from scratch (random init), single-channel grayscale input."""
import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

RES = 128            # network input resolution
MEAN, STD = 0.70, 0.18  # fixed normalisation constants (grayscale, light background)
NUM_KNOWN = 14
UNKNOWN_LABEL = 14


def load_image(path, res=RES):
    im = Image.open(path).convert("L")
    if im.size != (res, res):
        im = im.resize((res, res), Image.BILINEAR, reducing_gap=None)
    return np.asarray(im, dtype=np.uint8)


def load_images(img_dir, ids, res=RES, workers=8):
    from concurrent.futures import ThreadPoolExecutor
    paths = [os.path.join(img_dir, f"{i}.png") for i in ids]
    with ThreadPoolExecutor(workers) as ex:
        arrs = list(ex.map(lambda p: load_image(p, res), paths))
    return np.stack(arrs)  # N,H,W uint8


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
        o = F.relu(self.b1(self.c1(x)), inplace=True)
        o = self.b2(self.c2(o))
        return F.relu(o + (x if self.sc is None else self.sc(x)), inplace=True)


class Net(nn.Module):
    def __init__(self, num_classes=NUM_KNOWN, widths=(32, 64, 128, 256), depths=(2, 2, 2, 2), drop=0.2):
        super().__init__()
        w0 = widths[0]
        self.stem = nn.Sequential(
            nn.Conv2d(1, w0, 3, 2, 1, bias=False), nn.BatchNorm2d(w0), nn.ReLU(inplace=True),
            nn.Conv2d(w0, w0, 3, 1, 1, bias=False), nn.BatchNorm2d(w0), nn.ReLU(inplace=True),
        )
        layers, cin = [], w0
        for i, (w, d) in enumerate(zip(widths, depths)):
            for j in range(d):
                layers.append(Block(cin, w, 2 if (j == 0 and i > 0) else 1))
                cin = w
        self.layers = nn.Sequential(*layers)
        self.drop = nn.Dropout(drop)
        self.fc = nn.Linear(cin, num_classes)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
        for m in self.modules():  # zero-init last BN of each residual branch
            if isinstance(m, Block):
                nn.init.zeros_(m.b2.weight)

    def forward(self, x):
        x = self.layers(self.stem(x))
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return self.fc(self.drop(x))


def count_values(state_dict):
    return int(sum(v.numel() for v in state_dict.values()))


# ---------------------------------------------------------------- GPU pre-processing
def to_float(x_u8):
    """uint8 N,H,W tensor (on device) -> float N,1,H,W in [0,1]."""
    return x_u8.float().unsqueeze(1) / 255.0


def background(x):
    """Per-image background level = median of the 1-px border (bright for these images)."""
    b = torch.cat([x[:, :, 0, :], x[:, :, -1, :], x[:, :, :, 0], x[:, :, :, -1]], dim=2)
    return b.median(dim=2).values.view(-1, 1, 1, 1)


def normalize(x):
    return (x - MEAN) / STD


def augment(x, gen=None):
    """x: float N,1,H,W in [0,1] on GPU. Random rotation, flip, zoom, shift, contrast/brightness."""
    n, dev = x.shape[0], x.device
    bg = background(x)
    xc = x - bg
    th = torch.rand(n, device=dev) * 2 * math.pi
    s = torch.exp(torch.empty(n, device=dev).uniform_(math.log(0.8), math.log(1.25)))  # zoom
    asp = torch.exp(torch.empty(n, device=dev).uniform_(-0.1, 0.1))
    flip = (torch.rand(n, device=dev) < 0.5).float() * 2 - 1
    tx = torch.empty(n, device=dev).uniform_(-0.1, 0.1)
    ty = torch.empty(n, device=dev).uniform_(-0.1, 0.1)
    cos, sin = torch.cos(th), torch.sin(th)
    sx, sy = 1 / (s * asp), asp / s
    A = torch.stack([
        torch.stack([cos * sx * flip, -sin * sy, tx], 1),
        torch.stack([sin * sx * flip, cos * sy, ty], 1)], 1)
    grid = F.affine_grid(A, x.shape, align_corners=False)
    xc = F.grid_sample(xc, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    c = torch.empty(n, 1, 1, 1, device=dev).uniform_(0.75, 1.3)
    b = torch.empty(n, 1, 1, 1, device=dev).uniform_(-0.06, 0.06)
    x = xc * c + bg + b
    # light gaussian noise
    x = x + torch.randn_like(x) * torch.empty(n, 1, 1, 1, device=dev).uniform_(0, 0.02)
    # random erasing (small box) p=0.25
    H, W = x.shape[2:]
    m = (torch.rand(n, 1, 1, 1, device=dev) < 0.25)
    h = (0.1 + 0.2 * torch.rand(n, 1, 1, 1, device=dev)) * H
    w = (0.1 + 0.2 * torch.rand(n, 1, 1, 1, device=dev)) * W
    y0 = torch.rand(n, 1, 1, 1, device=dev) * (H - h)
    x0 = torch.rand(n, 1, 1, 1, device=dev) * (W - w)
    yy = torch.arange(H, device=dev).view(1, 1, H, 1).float()
    xx = torch.arange(W, device=dev).view(1, 1, 1, W).float()
    box = m & (yy >= y0) & (yy < y0 + h) & (xx >= x0) & (xx < x0 + w)
    return torch.where(box, bg.expand_as(x), x)


def dihedral_views(x):
    """8 rotation/flip views of a batch (deterministic TTA)."""
    out = []
    for f in (False, True):
        xf = torch.flip(x, dims=[3]) if f else x
        for k in range(4):
            out.append(torch.rot90(xf, k, dims=[2, 3]))
    return out


@torch.no_grad()
def predict_logits(models, x_u8, device, bs=100, tta=True, amp=False):
    """Per-image deterministic logits, averaged over TTA views and ensemble members.
    Each image is processed independently (BN in eval mode, no batch statistics)."""
    outs = []
    for i in range(0, len(x_u8), bs):
        xb = normalize(to_float(torch.as_tensor(x_u8[i:i + bs]).to(device)))
        views = dihedral_views(xb) if tta else [xb]
        acc = 0
        for m in models:
            for v in views:
                with torch.autocast("cuda", dtype=torch.float16, enabled=amp and device.type == "cuda"):
                    acc = acc + m(v.contiguous(memory_format=torch.channels_last)).float()
        outs.append((acc / (len(models) * len(views))).cpu())
    return torch.cat(outs).numpy()


@torch.no_grad()
def predict_feats_logits(model, x_u8, device, bs=100):
    """Per-image TTA-averaged penultimate features and logits (8 dihedral views, fp32, eval mode)."""
    fs, ls = [], []
    for i in range(0, len(x_u8), bs):
        xb = normalize(to_float(torch.as_tensor(x_u8[i:i + bs]).to(device)))
        f_acc, l_acc = 0, 0
        for v in dihedral_views(xb):
            h = model.layers(model.stem(v.contiguous(memory_format=torch.channels_last)))
            f = F.adaptive_avg_pool2d(h, 1).flatten(1).float()
            f_acc = f_acc + f
            l_acc = l_acc + model.fc(f)
        fs.append((f_acc / 8).cpu()); ls.append((l_acc / 8).cpu())
    return torch.cat(fs).numpy(), torch.cat(ls).numpy()


def cos_score(feats, protos):
    """Open-set score: max cosine similarity between the image feature and the class-mean prototypes."""
    fn = feats / np.linalg.norm(feats, axis=1, keepdims=True).clip(1e-12)
    pn = protos / np.linalg.norm(protos, axis=1, keepdims=True).clip(1e-12)
    return (fn @ pn.T).max(1)
