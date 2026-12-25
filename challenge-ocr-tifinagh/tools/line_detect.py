"""Image-driven line detector (no ground truth): projection-profile skew + profile bands.

Per image:
1. Ink map with the v3 rescue config (denoise, polarity normalized, text bright).
2. Skew: on a blurred, downscaled ink map, choose the rotation in [-20, 20] degrees (1-degree grid,
   then 0.25-degree refinement) that maximizes the variance of the row profile.
3. Rotate the ink map and the gray image by that angle. Smooth the row profile, then mark rows
   above baseline + 0.4*(peak - baseline) as text. Merge small gaps, drop thin bands, cap at 4.
4. Pad each band by 25% of its height, trim columns to the ink extent, and save the crop from the
   rotated gray image. Each crop is later read with frozen weights + R3, then joined top to bottom.
Writes OUT/crops/test/*.png, OUT/crops.csv, OUT/lines.json (the same format as tools/oracle_lines.py).

Usage: python tools/line_detect.py MANIFEST.csv IMAGES_DIR OUT_DIR
"""

from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import rescue  # noqa: E402

V3 = {"denoise": 1, "open": 1, "denoise_div": 3, "thr": 80}


def profile_score(img, angle):
    rows = np.asarray(img.rotate(angle, Image.Resampling.BILINEAR, expand=True, fillcolor=0), np.float32).mean(1)
    return float(rows.var())


def smooth(values, k):
    k = max(1, int(k)) | 1
    return np.convolve(values, np.ones(k) / k, mode="same")


def detect(path):
    gray = Image.open(path).convert("L")
    ink, _ = rescue.ink_map(gray, V3)
    blurred = ink.filter(ImageFilter.GaussianBlur(max(1.0, gray.height / 80)))
    scale = min(1.0, 600 / max(gray.size))
    small = blurred.resize((max(8, round(gray.width * scale)), max(8, round(gray.height * scale))))
    angle = max(range(-20, 21), key=lambda a: profile_score(small, a))
    angle = max(np.arange(angle - 1, angle + 1.01, 0.25), key=lambda a: profile_score(small, a))
    fill = int(np.median(np.asarray(gray)))
    gray_r = np.asarray(gray.rotate(angle, Image.Resampling.BILINEAR, expand=True, fillcolor=fill))
    ink_r = np.asarray(blurred.rotate(angle, Image.Resampling.BILINEAR, expand=True, fillcolor=0), np.float32)
    rows = smooth(ink_r.mean(1), ink_r.shape[0] / 40)
    base, peak = np.quantile(rows, 0.2), rows.max()
    if peak - base < 1e-3:
        return angle, []
    active = np.flatnonzero(rows > base + 0.4 * (peak - base))
    bands = np.split(active, np.flatnonzero(np.diff(active) > max(2, ink_r.shape[0] / 60)) + 1)
    bands = [b for b in bands if len(b)]
    if not bands:
        return angle, []
    tallest = max(len(b) for b in bands)
    bands = [b for b in bands if len(b) >= 0.3 * tallest]
    bands = sorted(bands, key=lambda b: -rows[b].sum())[:4]
    bands = sorted(bands, key=lambda b: b[0])
    crops = []
    for b in bands:
        pad = int(0.25 * len(b)) + 2
        top, bottom = max(0, b[0] - pad), min(gray_r.shape[0], b[-1] + pad + 1)
        cols = smooth(ink_r[top:bottom].mean(0), ink_r.shape[1] / 50)
        cbase, cpeak = np.quantile(cols, 0.2), cols.max()
        on = np.flatnonzero(cols > cbase + 0.15 * (cpeak - cbase))
        left, right = (max(0, on[0] - pad), min(gray_r.shape[1], on[-1] + pad + 1)) if len(on) else (0, gray_r.shape[1])
        crops.append(Image.fromarray(gray_r[top:bottom, left:right]))
    return angle, crops


def job(args):
    name, path, outdir = args
    angle, crops = detect(path)
    names = []
    for k, crop in enumerate(crops):
        crop_name = f"{Path(name).stem}__D{k + 1}.png"
        crop.save(Path(outdir) / "crops" / "test" / crop_name)
        names.append(crop_name)
    return name, float(angle), names


def main():
    manifest, images, outdir = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    (outdir / "crops" / "test").mkdir(parents=True, exist_ok=True)
    names = [r["image"] for r in csv.DictReader(open(manifest, encoding="utf-8"))]
    paths = {p.name: p for p in images.rglob("*.png") if p.name in set(names)}
    with ProcessPoolExecutor(8) as pool:
        results = list(pool.map(job, [(n, paths[n], str(outdir)) for n in names], chunksize=4))
    with open(outdir / "crops.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image", "parent", "line"])
        for name, _, crops in results:
            for k, c in enumerate(crops):
                writer.writerow([c, name, k + 1])
    (outdir / "lines.json").write_text(json.dumps({n: c for n, _, c in results}) + "\n")
    (outdir / "angles.json").write_text(json.dumps({n: a for n, a, _ in results}) + "\n")
    counts = {}
    for _, _, c in results:
        counts[len(c)] = counts.get(len(c), 0) + 1
    print("bands per image:", dict(sorted(counts.items())))


if __name__ == "__main__":
    main()
