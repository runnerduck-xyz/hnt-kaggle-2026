"""Reuse the verified scratch v1 network, recompute calibration from train only.

The packaged train.sh always trains the full model from random initialization.
Run from Challenge 2 with python -B runs/deadline_scoring/build.py runs/final_m64.
"""
import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZipFile, ZIP_DEFLATED
import torch
from safetensors.torch import load_file
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[2]
V1 = ROOT / "runs/final_v1/bundle.zip"
OUT = Path(sys.argv[1]).resolve()
assert OUT.parent == ROOT / "runs"
assert hashlib.sha256(V1.read_bytes()).hexdigest() == "aa0555fd146c5b0227eb0566d664fbe4ec879507938ade205d1ca430de742a07"
OUT.mkdir()
src = OUT / "source"
with ZipFile(V1) as z:
    for entry in z.namelist():
        if not entry.startswith("weights/"):
            z.extract(entry, src)
    checkpoint = ROOT / "runs/final_v1/weights/model.safetensors"
    assert checkpoint.read_bytes() == z.read("weights/model.safetensors")

cfgpath = src/"configs/final.json"
cfg = json.loads(cfgpath.read_text())
with safe_open(checkpoint,framework="pt") as w:
    assert json.loads(w.metadata()["config"]) == cfg and w.metadata()["seed"] == "0"
cfg["method"] = "rel_maha+entropy+m64"
cfgpath.write_text(json.dumps(cfg, indent=2)+"\n",encoding="utf-8",newline="\n")


def replace(name,old,new):
    path = src/name
    text = path.read_text(encoding="utf-8")
    assert text.count(old)==1
    path.write_text(text.replace(old,new),encoding="utf-8",newline="\n")


replace("common.py", '    return {"stat_means": means,', '''    # Use a shared prior of 64 observations to stabilize small classes.
    diff = z - means[labels]
    own = ((diff @ prec) * diff).sum(1)
    radii = torch.stack([(own[labels == c].sum() + 64 * own.mean()) /
                         ((labels == c).sum() + 64) for c in range(N_CLS)])
    return {"stat_radii": radii.clamp_min(1e-8), "stat_means": means,''')
replace("common.py", '    out["maha"] = d_cls.min(1).values', '''    out["maha"] = d_cls.min(1).values
    out["m64"] = (d_cls / st["stat_radii"]).min(1).values''')
replace("train.py", "    feats, logits = [], []", """    save_calibrated(net, imgs, y, cfg, dev, a.out, a.seed)


def save_calibrated(net, imgs, y, cfg, dev, output, seed):
    feats, logits = [], []""")
replace("train.py", '"seed": str(a.seed)', '"seed": str(seed)')
replace("train.py", '    out = Path(a.out)', '    out = Path(output)')

sys.path.insert(0, str(src))
import train
import common as C
import numpy as np
import pandas as pd
from PIL import Image

train.set_seed(0)
dev = "cuda" if torch.cuda.is_available() else "cpu"
net = C.make_net(cfg).to(dev)
prev = load_file(str(checkpoint))
net.load_state_dict({k[4:]:v for k,v in prev.items() if k.startswith("net.")},strict=True)
net.eval()
tr = pd.read_csv(ROOT/"data/train.csv")
assert len(tr) == tr.id.nunique() == 4800
imgs = (np.asarray(Image.open(ROOT/"data/train"/f"{i}.png").convert("L")) for i in tr.id)
print("Calibrating on",len(tr),"training images with", dev, flush=True)
train.save_calibrated(net, imgs, tr.label.values.astype(np.int64), cfg, dev, OUT/"weights", 0)
new = load_file(str(OUT/"weights/model.safetensors"))
assert all(torch.equal(v,new[k]) for k,v in prev.items() if k.startswith("net."))
assert set(new)-set(prev)=={"stat_radii","curve_m64"}
print("Original network identical. Largest class-mean drift:",
      (prev["stat_means"]-new["stat_means"]).abs().max().item())
archive = OUT/"bundle.zip"
with ZipFile(archive,"x",compression=ZIP_DEFLATED) as z:
    for name in ["train.sh","predict.sh","train.py","predict.py","common.py","requirements.txt","configs/final.json"]:
        z.write(src/name, name)
    z.write(OUT/"weights/model.safetensors","weights/model.safetensors")
digest = hashlib.sha256(archive.read_bytes()).hexdigest()
(OUT/"bundle.sha256").write_text(digest+"  bundle.zip\n",encoding="ascii")
print(digest)
