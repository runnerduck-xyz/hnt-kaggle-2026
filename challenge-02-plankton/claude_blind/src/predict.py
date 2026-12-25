"""Per-image inference. Each image -> 8 dihedral TTA views -> averaged penultimate features & logits
-> argmax class, or label 14 if max cosine similarity to the 14 class-mean prototypes is below a fixed
threshold. Prototypes and threshold are frozen values in weights/*.safetensors (computed from training
data only). No test statistics are used; each output depends only on that image."""
import argparse
import os

import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_file

from common import Net, cos_score, load_images, predict_feats_logits


def load_bundle(wdir, dev):
    sd = load_file(os.path.join(wdir, "model.safetensors"))
    ncls = sd["fc.weight"].shape[0]
    block_w = [sd[k].shape[0] for k in sorted(k for k in sd if k.startswith("layers.") and k.endswith(".c1.weight"))]
    widths = tuple(dict.fromkeys(block_w))  # unique stage widths, in order
    m = Net(ncls, widths=tuple(sorted(widths)))
    missing, unexpected = m.load_state_dict(sd, strict=False)
    assert not unexpected and all(k.endswith("num_batches_tracked") for k in missing), (missing, unexpected)
    m = m.to(dev).eval().to(memory_format=torch.channels_last)
    protos = load_file(os.path.join(wdir, "prototypes.safetensors"))["prototypes"].numpy()
    thr = float(load_file(os.path.join(wdir, "threshold.safetensors"))["threshold"].item())
    return m, protos, thr


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", required=True)
    p.add_argument("--test_csv", required=True)
    p.add_argument("--weights_dir", required=True)
    p.add_argument("--out_csv", required=True)
    p.add_argument("--img_dir", default=None)
    a = p.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ids = pd.read_csv(a.test_csv)["id"].astype(str).tolist()
    img_dir = a.img_dir or os.path.join(a.data_dir, "test")
    model, protos, thr = load_bundle(a.weights_dir, dev)
    X = load_images(img_dir, ids)
    feats, logits = predict_feats_logits(model, X, dev)
    s = cos_score(feats, protos)
    lab = logits.argmax(1)
    lab[s < thr] = 14
    os.makedirs(os.path.dirname(os.path.abspath(a.out_csv)), exist_ok=True)
    pd.DataFrame({"id": ids, "label": lab}).to_csv(a.out_csv, index=False)
    print(f"wrote {a.out_csv}: {len(ids)} rows, predicted unknown share {np.mean(lab == 14):.3f}, threshold {thr:.5f}")


if __name__ == "__main__":
    main()
