"""Copy a trained bundle model with a new quantile q: same weights and statistics, threshold
recomputed from the TRAINING images exactly as bundle/train.py does (identical to what
train.sh would save with the same seed and config q).

Usage: python runs/rethreshold.py <src_weights_dir> <dst_weights_dir> <q>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bundle"))
import common as C  # noqa: E402

src, dst, q = Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3])
dev = "cuda" if torch.cuda.is_available() else "cpu"
wf = str(src / "model.safetensors")
with safe_open(wf, framework="pt") as f:
    meta = f.metadata()
cfg = json.loads(meta["config"])
t = load_file(wf, device=dev)
net = C.make_net(cfg).to(dev)
net.load_state_dict({k[4:]: v for k, v in t.items() if k.startswith("net.")})
net.eval()
st = {k: v for k, v in t.items() if k.startswith("stat_")}
ref = {k[len("curve_"):]: v for k, v in t.items() if k.startswith("curve_")}

data = Path("data")
tr = pd.read_csv(data / "train.csv")
feats, logits = [], []
for i in tr.id:
    f, lg = C.embed_one(net, np.asarray(Image.open(data / "train" / f"{i}.png").convert("L")), cfg["size"], dev, **C.prep(cfg))
    feats.append(f)
    logits.append(lg)
s_train = C.method_score(torch.stack(feats), torch.stack(logits), st, cfg["method"], ref)
thr = torch.quantile(s_train, q).item()
old = float(meta["threshold"])
cfg["q"] = q
meta.update(config=json.dumps(cfg), threshold=repr(thr))
dst.mkdir(parents=True, exist_ok=True)
save_file({k: v.contiguous().cpu() for k, v in t.items()}, str(dst / "model.safetensors"), metadata=meta)
print(f"q {q}: threshold {thr:.5f} (was {old:.5f})")
