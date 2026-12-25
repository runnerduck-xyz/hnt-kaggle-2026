"""Extract frozen-backbone embeddings for train and test images.

Each image is embedded under 8 orientations (4 rotations x optional flip) and
the embeddings are averaged: plankton has no canonical orientation, so this
gives a rotation-invariant descriptor.

Usage: python src/features.py <backbone> [<backbone> ...]
Writes feats/<backbone>.npz with train, test, train_ids, train_labels, test_ids.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "feats"

# short name -> (timm model id, extra create_model kwargs)
BACKBONES = {
    "dinov2_s": ("vit_small_patch14_dinov2.lvd142m", {"img_size": 224}),
    "dinov2_b": ("vit_base_patch14_dinov2.lvd142m", {"img_size": 224}),
    "dinov2_l": ("vit_large_patch14_dinov2.lvd142m", {"img_size": 224}),
    "clip_b16": ("vit_base_patch16_clip_224.openai", {}),
    "convnext_t22k": ("convnext_tiny.fb_in22k", {}),
    "convnext_b22k": ("convnext_base.fb_in22k", {}),
    "eva02_s": ("eva02_small_patch14_224.mim_in22k", {}),
}


def load_images(ids, folder):
    out = []
    for i in ids:
        im = Image.open(folder / f"{i}.png").convert("L")
        out.append(np.asarray(im, dtype=np.uint8))
    return np.stack(out)  # N,H,W


@torch.no_grad()
def embed(model, imgs, mean, std, size, bs=64):
    dev = "cuda"
    mean = torch.tensor(mean, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(std, device=dev).view(1, 3, 1, 1)
    feats = []
    for s in range(0, len(imgs), bs):
        x = torch.from_numpy(imgs[s : s + bs]).to(dev).float().div(255)
        x = x[:, None].repeat(1, 3, 1, 1)
        if x.shape[-1] != size:
            x = torch.nn.functional.interpolate(x, size=(size, size), mode="bilinear", antialias=True)
        x = (x - mean) / std
        acc = 0
        for flip in (False, True):
            xf = x.flip(-1) if flip else x
            for k in range(4):
                xr = torch.rot90(xf, k, dims=(-2, -1))
                with torch.autocast("cuda", dtype=torch.float16):
                    f = model.forward_head(model.forward_features(xr), pre_logits=True)
                acc = acc + f.float()
        feats.append((acc / 8).cpu().numpy())
    return np.concatenate(feats)


def main(names):
    OUT.mkdir(exist_ok=True)
    tr = pd.read_csv(DATA / "train.csv")
    te = pd.read_csv(DATA / "test.csv")
    tr_imgs = load_images(tr.id, DATA / "train")
    te_imgs = load_images(te.id, DATA / "test")
    for name in names:
        dst = OUT / f"{name}.npz"
        if dst.exists():
            print("skip", name)
            continue
        mid, kw = BACKBONES[name]
        model = timm.create_model(mid, pretrained=True, num_classes=0, **kw).cuda().eval()
        cfg = timm.data.resolve_data_config({}, model=model)
        size = 224  # native image size; ViTs above are built for 224
        ftr = embed(model, tr_imgs, cfg["mean"], cfg["std"], size)
        fte = embed(model, te_imgs, cfg["mean"], cfg["std"], size)
        np.savez(dst, train=ftr, test=fte, train_ids=tr.id.values,
                 train_labels=tr.label.values, test_ids=te.id.values)
        print(name, ftr.shape, fte.shape, flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main(sys.argv[1:] or list(BACKBONES))
