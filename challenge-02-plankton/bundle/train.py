"""Train from scratch on DATA_DIR/train + train.csv; write OUT_DIR/model.safetensors.

The file holds the network weights, small Gaussian score statistics, 201-point
quantile curves of the training scores (for combined scorers), and in its
metadata the config plus the unknown threshold. The threshold is the q-quantile
of the chosen novelty score over the TRAINING images (TTA-averaged), so no
test data is ever used for calibration.

Usage: python train.py --data DATA_DIR --out OUT_DIR --seed SEED [--config configs/final.json]
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import save_file

import common as C

HERE = Path(__file__).resolve().parent


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def synth_outliers(x, y):
    """Cross-class CutMix from training images only: paste a large patch of a different-class image."""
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


def known_loss(kind, logits, y, w, ls):
    if kind == "cac":
        # logits are -distances: CE on -d plus 0.1 * distance to the true anchor
        return F.cross_entropy(logits, y, weight=w) + 0.1 * (-logits.gather(1, y[:, None])).mean()
    return F.cross_entropy(logits, y, weight=w, label_smoothing=ls)


def train_net(imgs, y, cfg, dev):
    net = C.make_net(cfg).to(dev)
    kind = cfg.get("loss", "ce")
    oe = cfg.get("oe", 0.0)
    cnt = np.bincount(y, minlength=C.N_CLS)
    w = torch.tensor(cnt.sum() / (C.N_CLS * np.maximum(cnt, 1)), dtype=torch.float32, device=dev)
    balanced = cfg.get("balanced", False)
    if balanced:
        # class-balanced sampling: every class drawn equally often; plain (unweighted) loss
        samp_w = torch.tensor(1.0 / cnt[y], dtype=torch.float32, device=dev)
        w = None
    X = torch.tensor(imgs, device=dev)
    Y = torch.tensor(y, device=dev)
    bs, epochs = cfg["bs"], cfg["epochs"]
    steps = epochs * int(np.ceil(len(Y) / bs))
    opt = torch.optim.SGD(net.parameters(), lr=cfg["lr"], momentum=0.9, weight_decay=cfg["wd"], nesterov=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=steps, pct_start=0.15)
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")
    ls = cfg.get("label_smoothing", 0.0)
    t0 = time.time()
    for ep in range(epochs):
        net.train()
        if balanced:
            perm = torch.multinomial(samp_w, len(Y), replacement=True)
        else:
            perm = torch.randperm(len(Y), device=dev)
        tot = 0.0
        for s in range(0, len(Y), bs):
            idx = perm[s:s + bs]
            x = C.augment(C.to_input(X[idx], cfg["size"], **C.prep(cfg)))
            yy = Y[idx]
            xo = synth_outliers(x, yy) if oe > 0 else x[:0]
            if kind == "arcface":
                net.head.target = torch.cat([yy, yy.new_full((len(xo),), -1)])
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
                _, lg_all = net(torch.cat([x, xo]))
                lg, lgo = lg_all[:len(x)].float(), lg_all[len(x):].float()
                loss = known_loss(kind, lg, yy, w, ls)
                if len(lgo):
                    loss = loss + oe * (-F.log_softmax(lgo, 1).mean(1)).mean()  # CE to uniform
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item() * len(idx)
        if (ep + 1) % 10 == 0 or ep == 0:
            print(f"epoch {ep + 1}/{epochs} loss {tot / len(Y):.4f} ({time.time() - t0:.0f}s)", flush=True)
    if kind == "arcface":
        net.head.target = None
    net.eval()
    return net


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--config", default=str(HERE / "configs" / "final.json"))
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    set_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    data = Path(a.data)
    tr = pd.read_csv(data / "train.csv")
    imgs = np.stack([np.asarray(Image.open(data / "train" / f"{i}.png").convert("L")) for i in tr.id])
    y = tr.label.values.astype(np.int64)
    print(f"train images {len(y)}, device {dev}, config {cfg}", flush=True)

    net = train_net(imgs, y, cfg, dev)

    feats, logits = [], []
    for im in imgs:
        f, lg = C.embed_one(net, im, cfg["size"], dev, **C.prep(cfg))
        feats.append(f)
        logits.append(lg)
    feats, logits = torch.stack(feats), torch.stack(logits)
    Yt = torch.tensor(y, device=dev)
    acc = (logits.argmax(1) == Yt).float().mean().item()
    st = C.fit_stats(feats, Yt)
    rs = C.raw_scores(feats, logits, st)
    levels = torch.linspace(0, 1, 201, device=dev)
    curves = {f"curve_{k}": torch.quantile(v.float(), levels) for k, v in rs.items()}
    ref = {k[len("curve_"):]: v for k, v in curves.items()}
    s_train = C.method_score(feats, logits, st, cfg["method"], ref)
    thr = torch.quantile(s_train, cfg["q"]).item()

    tensors = {f"net.{k}": v.detach().float().contiguous().cpu() for k, v in net.state_dict().items()}
    tensors.update({k: v.contiguous().cpu() for k, v in st.items()})
    tensors.update({k: v.contiguous().cpu() for k, v in curves.items()})
    n_all = C.count_tensors(tensors.values())
    assert n_all <= C.PARAM_LIMIT, f"{n_all} > {C.PARAM_LIMIT}"
    meta = {"config": json.dumps(cfg), "threshold": repr(thr), "seed": str(a.seed),
            "train_acc_tta": f"{acc:.4f}", "n_values": str(n_all)}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out / "model.safetensors"), metadata=meta)
    print(f"saved {out / 'model.safetensors'}: {n_all:,} values, train acc (TTA) {acc:.4f}, "
          f"threshold {thr:.5f} ({cfg['method']} q={cfg['q']})", flush=True)


if __name__ == "__main__":
    main()
