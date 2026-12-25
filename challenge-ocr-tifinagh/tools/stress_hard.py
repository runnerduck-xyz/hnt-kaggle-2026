"""Third frozen manifest: harder, multi-line layouts built only from dev-half originals.

Each item stacks 1-3 dev originals vertically (reading order top to bottom, texts joined by a
space), then applies stronger corruption: blocky (pixelated) illumination tiles, grid lines and
scratches, large spots, rotation up to +/-18 degrees, curved warp, contrast loss, blur, noise.
Never uses final-half or fitting images.

Usage: python tools/stress_hard.py --data data --out data/stress
"""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import random
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from competition import visual_features  # noqa: E402
from stress import blur, contrast, gradient, lowres, noise, sha256, tint  # noqa: E402

SEED = 303
ITEMS = 690


def stack(paths, rng):
    images = [Image.open(p).convert("RGB") for p in paths]
    # Rescale lines to similar glyph height, as on a printed block.
    height = int(np.median([im.height for im in images]))
    images = [im.resize((max(8, round(im.width * height / im.height)), height)) for im in images]
    gap = int(rng.uniform(0.0, 0.35) * height)
    width = max(im.width for im in images)
    fill = tuple(int(v) for v in np.median(np.asarray(images[0]).reshape(-1, 3), 0))
    canvas = Image.new("RGB", (width, len(images) * height + (len(images) - 1) * gap), fill)
    align = rng.choice(["left", "center"])
    for k, im in enumerate(images):
        x = 0 if align == "left" else (width - im.width) // 2
        canvas.paste(im, (x, k * (height + gap)))
    return canvas, fill


def warp(image, rng, fill, record):
    arr = np.asarray(image)
    h, w = arr.shape[:2]
    amp = rng.uniform(0.0, 0.08) * h
    period = rng.uniform(0.8, 2.0) * w
    phase = rng.uniform(0, 2 * math.pi)
    pad = int(math.ceil(amp)) + 2
    out = np.empty((h + 2 * pad, w, 3), dtype=np.uint8)
    out[:] = fill
    for x in range(w):
        s = int(round(amp * math.sin(2 * math.pi * x / period + phase)))
        out[pad + s:pad + s + h, x] = arr[:, x]
    angle = rng.uniform(-18, 18)
    record.update(warp_amp=round(amp, 1), rotate=round(angle, 1))
    return Image.fromarray(out).rotate(angle, Image.Resampling.BILINEAR, expand=True, fillcolor=fill)


def blocky_illumination(arr, rng, record):
    h, w = arr.shape[:2]
    tile = rng.randint(8, 40)
    field = np.repeat(np.repeat(np.random.default_rng(rng.randrange(2**31)).uniform(
        0.7, 1.15, (h // tile + 1, w // tile + 1)), tile, 0), tile, 1)[:h, :w]
    record["block_tile"] = tile
    return arr * field[..., None]


def clutter(image, rng, record):
    draw = ImageDraw.Draw(image)
    w, h = image.size
    lines = rng.randint(0, 4)
    for _ in range(lines):
        shade = rng.choice([(20, 20, 20), (235, 235, 235)])
        draw.line([(rng.uniform(0, w), rng.uniform(0, h)), (rng.uniform(0, w), rng.uniform(0, h))],
                  fill=shade, width=rng.randint(1, 3))
    if rng.random() < 0.25:
        step = rng.randint(25, 60)
        for x in range(0, w, step):
            draw.line([(x, 0), (x, h)], fill=(200, 200, 200), width=1)
        for y in range(0, h, step):
            draw.line([(0, y), (w, y)], fill=(200, 200, 200), width=1)
        record["grid"] = step
    spots = rng.randint(0, 6)
    for _ in range(spots):
        r = rng.uniform(0.02, 0.07) * h + 2
        x, y = rng.uniform(0, w), rng.uniform(0, h)
        draw.ellipse((x - r, y - r, x + r, y + r), fill=rng.choice([(15, 15, 15), (245, 245, 245)]))
    record.update(scratches=lines, spots=spots)
    return image


def build(job):
    sources, target, seed = job
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    record = {"lines": len(sources)}
    image, fill = stack(sources, rng)
    image = warp(image, rng, fill, record)
    image = clutter(image, rng, record)
    if rng.random() < 0.5:
        image = blur(image, rng, 0.5, 2.0, record)
    if rng.random() < 0.5:
        image = lowres(image, rng, 1.5, 4.0, record)
    arr = np.asarray(image, np.float32)
    if rng.random() < 0.4:
        arr = blocky_illumination(arr, rng, record)
    arr = contrast(arr, rng, 0.15, 0.7, record)
    if rng.random() < 0.5:
        arr = gradient(arr, rng, record)
    if rng.random() < 0.4:
        arr = tint(arr, rng, record)
    if rng.random() < 0.2:
        arr, record["invert"] = 255 - arr, True
    arr = noise(arr, rng, np_rng, record)
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).save(target)
    ratio, local, edge = visual_features(target)
    record.update(aspect=round(ratio, 3), contrast=round(local, 2), edge=round(edge, 2))
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("data/stress"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    with (args.out / "dev.csv").open(encoding="utf-8") as handle:
        dev = {}
        for row in csv.DictReader(handle):
            dev[row["source"]] = row["text"]
    originals = sorted(dev)
    paths = {p.name: p for p in (args.data / "train").rglob("*.png") if p.name in dev}
    rng = random.Random(SEED)
    folder = args.out / "dev_hard"
    folder.mkdir(parents=True, exist_ok=True)
    jobs, meta = [], []
    for k in range(ITEMS):
        count = rng.choices([1, 2, 3], [0.3, 0.45, 0.25])[0]
        chosen = rng.sample(originals, count)
        name = f"hard_{k:04d}.png"
        jobs.append(([paths[c] for c in chosen], folder / name, rng.randrange(2**31)))
        meta.append((name, " ".join(dev[c] for c in chosen), "+".join(chosen)))
    with ProcessPoolExecutor(args.workers) as pool:
        records = list(pool.map(build, jobs, chunksize=4))
    manifest = args.out / "dev_hard.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image", "text", "source", "recipe", "seed", "contrast", "aspect", "params"])
        for (name, text, source), (_, _, seed), record in zip(meta, jobs, records):
            writer.writerow([name, text, source, f"lines{record['lines']}", seed, record["contrast"],
                             record["aspect"], json.dumps(record)])
    contrasts = [r["contrast"] for r in records]
    summary = {"items": len(records), "manifest_sha256": sha256(manifest),
               "generator_sha256": sha256(__file__),
               "contrast_q10_q50_q90": [round(float(q), 1) for q in np.quantile(contrasts, (.1, .5, .9))],
               "aspect_q10_q50_q90": [round(float(q), 2) for q in
                                      np.quantile([r["aspect"] for r in records], (.1, .5, .9))],
               "edge_median": round(float(np.median([r["edge"] for r in records])), 2),
               "lines": {n: sum(r["lines"] == n for r in records) for n in (1, 2, 3)}}
    (args.out / "dev_hard_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
