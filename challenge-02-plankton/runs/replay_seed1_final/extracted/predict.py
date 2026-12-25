"""Predict labels for the ids in TEST_CSV using WEIGHTS_DIR/model.safetensors.

Every image is processed alone (its 8 TTA views form one forward pass), so the
output for an image never depends on which other images are present or their
order. No statistic is computed over the test set.

Usage: python predict.py --data DATA_DIR --test-csv TEST_CSV --weights WEIGHTS_DIR --out OUT_CSV
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load_file

import common as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder holding test/<id>.png")
    ap.add_argument("--test-csv", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    wf = str(Path(a.weights) / "model.safetensors")
    with safe_open(wf, framework="pt") as f:
        meta = f.metadata()
    cfg = json.loads(meta["config"])
    thr = float(meta["threshold"])
    t = load_file(wf, device=dev)
    net = C.make_net(cfg).to(dev)
    net.load_state_dict({k[4:]: v for k, v in t.items() if k.startswith("net.")})
    net.eval()
    st = {k: v for k, v in t.items() if k.startswith("stat_")}
    ref = {k[len("curve_"):]: v for k, v in t.items() if k.startswith("curve_")}

    data = Path(a.data)
    img_dir = data / "test" if (data / "test").is_dir() else data
    ids = pd.read_csv(a.test_csv)["id"].astype(str).tolist()
    labels = []
    for i in ids:
        im = np.asarray(Image.open(img_dir / f"{i}.png").convert("L"))
        f, lg = C.embed_one(net, im, cfg["size"], dev, **C.prep(cfg))
        s = C.method_score(f[None], lg[None], st, cfg["method"], ref)[0].item()
        labels.append(C.UNK if s > thr else int(lg.argmax().item()))
    pd.DataFrame({"id": ids, "label": labels}).to_csv(a.out, index=False)
    lab = np.array(labels)
    print(f"wrote {a.out}: {len(ids)} rows, unknown share {(lab == C.UNK).mean():.3f}")


if __name__ == "__main__":
    main()
