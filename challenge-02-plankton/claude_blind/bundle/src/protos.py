"""Compute class-mean feature prototypes of a trained run from its own TRAINING images (TTA features),
save them as prototypes.safetensors, and (if the run has held-out images) save held-out cos scores."""
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_file, save_file

from common import RES, Net, cos_score, load_images, predict_feats_logits

p = argparse.ArgumentParser()
p.add_argument("--run", required=True)
p.add_argument("--data_dir", required=True)
p.add_argument("--cache_dir", default=None)
a = p.parse_args()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
meta = json.load(open(os.path.join(a.run, "meta.json")))
df = pd.read_csv(os.path.join(a.data_dir, "train.csv"))
cache = os.path.join(a.cache_dir, f"train_{RES}.npz") if a.cache_dir else None
if cache and os.path.exists(cache):
    z = np.load(cache, allow_pickle=True); idx = {k: i for i, k in enumerate(z["ids"])}
    X = z["X"][[idx[i] for i in df.id]]
else:
    X = load_images(os.path.join(a.data_dir, "train"), df.id.tolist())
y_all = df.label.values
# reproduce the split of train.py
hold = [int(c) for c in meta["holdout_classes"].split(",") if c != ""]
rng = np.random.RandomState(1234)
is_unk = np.isin(y_all, hold); known_idx = np.nonzero(~is_unk)[0]; val_idx = []
if meta["val_frac"] > 0:
    for c in np.unique(y_all[known_idx]):
        ii = rng.permutation(known_idx[y_all[known_idx] == c])
        val_idx += ii[: int(round(len(ii) * meta["val_frac"]))].tolist()
val_idx = np.array(sorted(val_idx), dtype=int)
tr_idx = np.setdiff1d(known_idx, val_idx)
kc = np.array(meta["known_classes"]); cm = {c: i for i, c in enumerate(kc)}
m = Net(len(kc), widths=tuple(int(v) for v in meta["widths"].split(",")))
m.load_state_dict(load_file(os.path.join(a.run, "model.safetensors")), strict=False)
m = m.to(dev).eval().to(memory_format=torch.channels_last)
ftr, _ = predict_feats_logits(m, X[tr_idx], dev)
ytr = np.array([cm[c] for c in y_all[tr_idx]])
protos = np.stack([ftr[ytr == c].mean(0) for c in range(len(kc))]).astype(np.float32)
save_file({"prototypes": torch.from_numpy(protos)}, os.path.join(a.run, "prototypes.safetensors"))
np.save(os.path.join(a.run, "train_cos.npy"), cos_score(ftr, protos))  # used for quantile-matched threshold transfer
ev = np.concatenate([val_idx, np.nonzero(is_unk)[0]]).astype(int)
if len(ev):
    fev, lev = predict_feats_logits(m, X[ev], dev)
    np.savez(os.path.join(a.run, "val_cos.npz"), cos=cos_score(fev, protos), logits=lev, y=y_all[ev],
             is_unk=is_unk[ev], known_classes=kc)
print("prototypes", protos.shape, "saved for", a.run)
