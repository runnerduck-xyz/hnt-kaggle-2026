"""Train one model from scratch.

Modes
  --holdout_classes "a,b,c"  : simulated open-set run. Those classes are removed from training,
                               and a stratified --val_frac of the remaining classes is held out.
                               Saves val logits for known-val and all held-out-class images.
  --val_frac f (no holdout)  : 14-class calibration run with a stratified held-out split.
  --val_frac 0               : final run on all training images.
"""
import argparse
import json
import math
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from common import RES, Net, augment, count_values, load_images, normalize, predict_logits, to_float


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--cache_dir", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--bs", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--wd", type=float, default=5e-4)
    p.add_argument("--ls", type=float, default=0.0)
    p.add_argument("--val_frac", type=float, default=0.0)
    p.add_argument("--holdout_classes", default="")
    p.add_argument("--subset", type=int, default=0, help="debug: use only N train images")
    p.add_argument("--widths", default="32,64,128,256")
    p.add_argument("--balance_pow", type=float, default=0.5,
                   help="class sampling mass ~ n_c^balance_pow (1 = natural, 0 = uniform)")
    p.add_argument("--ema", type=float, default=0.996)
    return p.parse_args()


def main():
    a = get_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(a.out_dir, exist_ok=True)
    df = pd.read_csv(os.path.join(a.data_dir, "train.csv"))
    if a.subset:
        df = df.sample(a.subset, random_state=a.seed).reset_index(drop=True)

    # ---- images (cached as uint8 at RES)
    cache = os.path.join(a.cache_dir, f"train_{RES}.npz") if a.cache_dir else None
    if cache and os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        idx = {k: i for i, k in enumerate(z["ids"])}
        X = z["X"][[idx[i] for i in df.id]]
    else:
        X = load_images(os.path.join(a.data_dir, "train"), df.id.tolist())
        if cache and not a.subset:
            os.makedirs(a.cache_dir, exist_ok=True)
            np.savez(cache, X=X, ids=np.array(df.id.tolist(), dtype=object))
    y_all = df.label.values

    # ---- splits
    hold = [int(c) for c in a.holdout_classes.split(",") if c != ""]
    rng = np.random.RandomState(1234)  # split is fixed across seeds
    is_unk = np.isin(y_all, hold)
    known_idx = np.nonzero(~is_unk)[0]
    val_idx = []
    if a.val_frac > 0:
        for c in np.unique(y_all[known_idx]):
            ii = known_idx[y_all[known_idx] == c]
            ii = rng.permutation(ii)
            val_idx += ii[: int(round(len(ii) * a.val_frac))].tolist()
    val_idx = np.array(sorted(val_idx), dtype=int)
    tr_idx = np.setdiff1d(known_idx, val_idx)
    known_classes = sorted(set(y_all[tr_idx].tolist()))
    cmap = {c: i for i, c in enumerate(known_classes)}  # original label -> model output index
    ncls = len(known_classes)
    ytr = np.array([cmap[c] for c in y_all[tr_idx]])
    print(f"train {len(tr_idx)}  val_known {len(val_idx)}  unk {is_unk.sum()}  classes {known_classes}", flush=True)

    Xtr = torch.as_tensor(X[tr_idx]).to(dev)
    Ytr = torch.as_tensor(ytr).to(dev)
    counts = np.bincount(ytr, minlength=ncls)
    w = (counts ** a.balance_pow / counts)[ytr]
    w = torch.as_tensor(w / w.sum(), dtype=torch.float)

    widths = tuple(int(v) for v in a.widths.split(","))
    model = Net(ncls, widths=widths).to(dev).to(memory_format=torch.channels_last)
    # EMA of weights AND buffers with warm-up decay min(ema, (1+t)/(10+t)) so the random init is forgotten
    import copy
    ema_model = copy.deepcopy(model).eval()
    for p_ in ema_model.parameters():
        p_.requires_grad_(False)
    ema_t = [0]

    def ema_update():
        ema_t[0] += 1
        d = min(a.ema, (1 + ema_t[0]) / (10 + ema_t[0]))
        with torch.no_grad():
            ep_ = [v for v in ema_model.state_dict().values() if v.dtype.is_floating_point]
            mp_ = [v for v in model.state_dict().values() if v.dtype.is_floating_point]
            torch._foreach_lerp_(ep_, mp_, 1 - d)
    decay, no_decay = [], []
    for n_, p_ in model.named_parameters():
        (no_decay if p_.ndim <= 1 else decay).append(p_)
    opt = torch.optim.SGD([{"params": decay, "weight_decay": a.wd}, {"params": no_decay, "weight_decay": 0}],
                          lr=a.lr, momentum=0.9, nesterov=True)
    steps_per_epoch = max(1, len(tr_idx) // a.bs)
    total = steps_per_epoch * a.epochs
    warm = steps_per_epoch * 3
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")
    print(f"params(values) {count_values(model.state_dict())}", flush=True)

    t0 = time.time()
    for ep in range(a.epochs):
        model.train()
        tl, tc, tn = 0.0, 0, 0
        for _ in range(steps_per_epoch):
            bi = torch.multinomial(w, a.bs, replacement=True).to(dev)
            xb = normalize(augment(to_float(Xtr[bi]))).contiguous(memory_format=torch.channels_last)
            yb = Ytr[bi]
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
                out = model(xb)
                loss = F.cross_entropy(out.float(), yb, label_smoothing=a.ls)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); sched.step()
            ema_update()
            tl += loss.item() * len(yb); tc += (out.argmax(1) == yb).sum().item(); tn += len(yb)
        if ep % 10 == 0 or ep == a.epochs - 1:
            msg = f"ep {ep} loss {tl / tn:.4f} acc {tc / tn:.3f} lr {sched.get_last_lr()[0]:.4f} t {time.time() - t0:.0f}s"
            if len(val_idx):
                yv = np.array([cmap[c] for c in y_all[val_idx]])
                lv = predict_logits([ema_model], X[val_idx], dev, tta=False)
                model.eval(); lr_ = predict_logits([model], X[val_idx], dev, tta=False); model.train()
                msg += f" | val acc ema {(lv.argmax(1) == yv).mean():.3f} raw {(lr_.argmax(1) == yv).mean():.3f}"
            print(msg, flush=True)
    train_time = time.time() - t0

    final = ema_model.eval()
    sd = {k: v.detach().float().cpu().contiguous() for k, v in final.state_dict().items()
          if not k.endswith("num_batches_tracked")}
    save_file(sd, os.path.join(a.out_dir, "model.safetensors"))
    meta = dict(vars(a), known_classes=known_classes, train_time_s=train_time, values=count_values(sd))
    json.dump(meta, open(os.path.join(a.out_dir, "meta.json"), "w"), indent=1)

    # ---- held-out logits for evaluation
    ev = np.concatenate([val_idx, np.nonzero(is_unk)[0]]).astype(int)
    if len(ev):
        lg = predict_logits([final], X[ev], dev, tta=True)
        np.savez(os.path.join(a.out_dir, "val_logits.npz"), logits=lg, y=y_all[ev],
                 is_unk=is_unk[ev], known_classes=np.array(known_classes))
    print(f"done train_time {train_time:.0f}s values {meta['values']}", flush=True)


if __name__ == "__main__":
    main()
