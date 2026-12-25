"""Known-boundary line diagnostic on labeled dev composites (dev_hard, dev_faint).

Ground-truth geometry is recovered by replaying each composite's seeded generator with a
label-capturing stack/warp (same random draws). The rebuilt image must be byte-identical to the
stored PNG, which proves the label mask matches the degraded pixels. Each line is then cut from
the SAME stored degraded image along its known boundary: the known rotation is undone and the
per-column warp is followed. Each line crop is read with frozen weights and recipe R3, and the
lines are joined top to bottom with a space. Ground-truth geometry stays inside this diagnostic.

Usage: python tools/oracle_lines.py SET {dev_hard|dev_faint} OUT_DIR
Writes OUT_DIR/crops/test/*.png, OUT_DIR/crops.csv, OUT_DIR/geometry_check.json.
"""

from concurrent.futures import ProcessPoolExecutor
import csv
import io
import json
import math
from pathlib import Path
import random
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import stress  # noqa: E402
import stress_hard  # noqa: E402

_LABEL = {}
_orig_contrast = stress.contrast


def stack_labels(paths, rng):
    images = [Image.open(p).convert("RGB") for p in paths]
    height = int(np.median([im.height for im in images]))
    images = [im.resize((max(8, round(im.width * height / im.height)), height)) for im in images]
    gap = int(rng.uniform(0.0, 0.35) * height)
    width = max(im.width for im in images)
    fill = tuple(int(v) for v in np.median(np.asarray(images[0]).reshape(-1, 3), 0))
    canvas = Image.new("RGB", (width, len(images) * height + (len(images) - 1) * gap), fill)
    label = Image.new("L", canvas.size, 0)
    align = rng.choice(["left", "center"])
    for k, im in enumerate(images):
        x = 0 if align == "left" else (width - im.width) // 2
        canvas.paste(im, (x, k * (height + gap)))
        label.paste(Image.new("L", im.size, k + 1), (x, k * (height + gap)))
    _LABEL["img"] = label
    return canvas, fill


def warp_labels(image, rng, fill, record):
    arr = np.asarray(image)
    lab = np.asarray(_LABEL["img"])
    h, w = arr.shape[:2]
    amp = rng.uniform(0.0, 0.08) * h
    period = rng.uniform(0.8, 2.0) * w
    phase = rng.uniform(0, 2 * math.pi)
    pad = int(math.ceil(amp)) + 2
    out = np.empty((h + 2 * pad, w, 3), dtype=np.uint8)
    out[:] = fill
    lout = np.zeros((h + 2 * pad, w), dtype=np.uint8)
    for x in range(w):
        s = int(round(amp * math.sin(2 * math.pi * x / period + phase)))
        out[pad + s:pad + s + h, x] = arr[:, x]
        lout[pad + s:pad + s + h, x] = lab[:, x]
    angle = rng.uniform(-18, 18)
    record.update(warp_amp=round(amp, 1), rotate=round(angle, 1))
    _LABEL["img"] = Image.fromarray(lout).rotate(angle, Image.Resampling.NEAREST, expand=True, fillcolor=0)
    _LABEL["angle"] = angle
    return Image.fromarray(out).rotate(angle, Image.Resampling.BILINEAR, expand=True, fillcolor=fill)


def faint_contrast(arr, rng, low, high, record):
    return _orig_contrast(arr, rng, 0.04, 0.2, record)


def line_crops(degraded, label, angle, count):
    """Undo the known rotation, then follow each line's per-column extent (undoing the warp)."""
    gray = degraded.convert("L")
    fill = int(np.median(np.asarray(gray)))
    upright = np.asarray(gray.rotate(-angle, Image.Resampling.BILINEAR, expand=True, fillcolor=fill))
    lab = np.asarray(label.rotate(-angle, Image.Resampling.NEAREST, expand=True, fillcolor=0))
    crops = []
    for k in range(1, count + 1):
        mask = lab == k
        cols = np.flatnonzero(mask.any(0))
        if not len(cols):
            crops.append(None)
            continue
        tops = np.array([np.flatnonzero(mask[:, x])[0] for x in cols])
        bottoms = np.array([np.flatnonzero(mask[:, x])[-1] for x in cols])
        height = int(np.median(bottoms - tops + 1))
        strip = np.full((height, len(cols)), fill, np.uint8)
        for j, x in enumerate(cols):
            top = int(round((tops[j] + bottoms[j] + 1) / 2 - height / 2))
            lo, hi = max(0, top), min(upright.shape[0], top + height)
            strip[lo - top:hi - top, j] = upright[lo:hi, x]
        crops.append(Image.fromarray(strip))
    return crops


def job(args):
    name, sources, seed, stored, faint, outdir = args
    stress_hard.stack, stress_hard.warp = stack_labels, warp_labels
    stress_hard.contrast = faint_contrast if faint else _orig_contrast
    buffer = io.BytesIO()
    target = Path(outdir) / "_rebuild" / name
    stress_hard.build((sources, target, seed))
    identical = target.read_bytes() == Path(stored).read_bytes()
    target.unlink()
    degraded = Image.open(stored)
    if _LABEL["img"].size != degraded.size:
        return name, identical, False, []
    crops = line_crops(degraded, _LABEL["img"], _LABEL["angle"], len(sources))
    names = []
    for k, crop in enumerate(crops):
        if crop is None:
            names.append(None)
            continue
        crop_name = f"{name[:-4]}__L{k + 1}.png"
        crop.save(Path(outdir) / "crops" / "test" / crop_name)
        names.append(crop_name)
    del buffer
    return name, identical, True, names


def main():
    key, outdir = sys.argv[1], Path(sys.argv[2])
    manifest = ROOT / f"data/stress/{key}.csv"
    images = ROOT / f"data/stress/{key}"
    (outdir / "crops" / "test").mkdir(parents=True, exist_ok=True)
    (outdir / "_rebuild").mkdir(parents=True, exist_ok=True)
    train = {p.name: p for p in (ROOT / "data/train").rglob("*.png")}
    rows = list(csv.DictReader(open(manifest, encoding="utf-8")))
    jobs = [(r["image"], [train[s] for s in r["source"].split("+")], int(r["seed"]), images / r["image"],
             key == "dev_faint", str(outdir)) for r in rows]
    with ProcessPoolExecutor(8) as pool:
        results = list(pool.map(job, jobs, chunksize=4))
    (outdir / "_rebuild").rmdir()
    check = {"items": len(results), "pixels_identical": sum(r[1] for r in results),
             "label_size_ok": sum(r[2] for r in results),
             "missing_line_crops": sum(n is None for r in results for n in r[3])}
    with open(outdir / "crops.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image", "parent", "line"])
        for name, _, _, names in results:
            for k, crop in enumerate(names):
                if crop:
                    writer.writerow([crop, name, k + 1])
    (outdir / "lines.json").write_text(json.dumps({r[0]: r[3] for r in results}) + "\n")
    (outdir / "geometry_check.json").write_text(json.dumps(check, indent=1) + "\n")
    print(json.dumps(check))


if __name__ == "__main__":
    main()
