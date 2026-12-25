"""Build frozen, train-only synthetic stress manifests from the seed-42 holdout.

The holdout originals are split into two disjoint halves (dev, final). Each original gets
two corrupted variants with different recipes. Text and reading order are preserved: only
photometric corruption, blur, resolution loss, clutter and mild frame-preserving geometry.

Usage: python tools/stress.py --data data --out data/stress
"""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from competition import dataset_split, read_rows, train_csv, visual_features  # noqa: E402

SPLIT_SEED = 42          # control holdout split
HALF_SEED = 7            # dev/final halving of holdout originals
MANIFEST_SEEDS = {"dev": 101, "final": 202}
VARIANTS = 2
RECIPES = {              # name: weight
    "contrast_noise": 2, "blur": 2, "lowres": 2, "combo": 3, "combo_clutter": 3, "geo": 2,
}


def scale_of(image):
    """Rough glyph-size scale: train text lines are ~60-100 px tall."""
    return max(0.5, min(3.0, image.height / 90))


def contrast(arr, rng, low, high, record):
    alpha = rng.uniform(low, high)
    mean = arr.reshape(-1, 3).mean(0)
    record["contrast_alpha"] = round(alpha, 3)
    return mean + (arr - mean) * alpha


def tint(arr, rng, record):
    color = np.array([rng.uniform(40, 235) for _ in range(3)])
    weight = rng.uniform(0.2, 0.6)
    record["tint"] = [round(weight, 2)] + [int(c) for c in color]
    return arr * (1 - weight) + color * weight


def blur(image, rng, low, high, record):
    radius = min(7.0, max(0.6, rng.uniform(low, high) * scale_of(image)))
    record["blur_radius"] = round(radius, 2)
    return image.filter(ImageFilter.GaussianBlur(radius))


def lowres(image, rng, low, high, record):
    factor = min(10.0, max(1.8, rng.uniform(low, high) * scale_of(image)))
    nearest = rng.random() < 0.5
    record["lowres_factor"] = round(factor, 2)
    record["lowres_up"] = "nearest" if nearest else "bilinear"
    small = image.resize((max(4, round(image.width / factor)), max(4, round(image.height / factor))),
                         Image.Resampling.BOX)
    return small.resize(image.size, Image.Resampling.NEAREST if nearest
                        else Image.Resampling.BILINEAR)


def noise(arr, rng, np_rng, record):
    sigma = rng.uniform(3, 10)
    record["noise_sigma"] = round(sigma, 1)
    arr = arr + np_rng.normal(0, sigma, arr.shape[:2])[..., None]
    speckle = np_rng.random(arr.shape[:2]) < rng.uniform(0.0, 0.004)
    arr[speckle] = np_rng.choice([20.0, 235.0])
    return arr


def gradient(arr, rng, record):
    h, w = arr.shape[:2]
    angle = rng.uniform(0, 2 * math.pi)
    low, high = rng.uniform(0.45, 0.85), rng.uniform(1.0, 1.25)
    y, x = np.mgrid[0:h, 0:w]
    ramp = (x * math.cos(angle) + y * math.sin(angle))
    ramp = (ramp - ramp.min()) / max(1e-6, np.ptp(ramp))
    record["gradient"] = [round(low, 2), round(high, 2)]
    return arr * (low + (high - low) * ramp)[..., None]


def spots(image, rng, record):
    draw = ImageDraw.Draw(image)
    count = rng.randint(2, 8)
    record["spots"] = count
    for _ in range(count):
        r = rng.uniform(0.02, 0.08) * image.height + 1
        x, y = rng.uniform(0, image.width), rng.uniform(0, image.height)
        shade = rng.choice([(15, 15, 15), (240, 240, 240), (200, 120, 120)])
        draw.ellipse((x - r, y - r, x + r, y + r), fill=shade)
    return image


def geometry(image, rng, record):
    """Sine warp plus small rotation, padding so no glyph leaves the frame."""
    arr = np.asarray(image)
    h, w = arr.shape[:2]
    amp = rng.uniform(0.04, 0.12) * h
    period = rng.uniform(0.6, 1.6) * w
    phase = rng.uniform(0, 2 * math.pi)
    pad = int(math.ceil(amp)) + 2
    fill = np.median(arr.reshape(-1, 3), 0).astype(np.uint8)
    canvas = np.empty((h + 2 * pad, w, 3), dtype=np.uint8)
    canvas[:] = fill
    for x in range(w):
        shift = int(round(amp * math.sin(2 * math.pi * x / period + phase)))
        canvas[pad + shift:pad + shift + h, x] = arr[:, x]
    angle = rng.uniform(-10, 10)
    record["warp_amp"] = round(amp, 1)
    record["rotate"] = round(angle, 1)
    return Image.fromarray(canvas).rotate(angle, Image.Resampling.BILINEAR, expand=True,
                                          fillcolor=tuple(int(v) for v in fill))


def corrupt(image, recipe, seed):
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    record = {"recipe": recipe}
    image = image.convert("RGB")
    if recipe == "geo":
        image = geometry(image, rng, record)
        image = blur(image, rng, 0.3, 1.0, record)
        arr = contrast(np.asarray(image, np.float32), rng, 0.25, 0.6, record)
    elif recipe == "blur":
        image = blur(image, rng, 1.0, 3.0, record)
        arr = contrast(np.asarray(image, np.float32), rng, 0.3, 0.8, record)
    elif recipe == "lowres":
        image = lowres(image, rng, 2.5, 6.0, record)
        arr = contrast(np.asarray(image, np.float32), rng, 0.3, 0.8, record)
    elif recipe == "contrast_noise":
        arr = contrast(np.asarray(image, np.float32), rng, 0.08, 0.3, record)
        arr = noise(arr, rng, np_rng, record)
    else:  # combo, combo_clutter
        if recipe == "combo_clutter":
            image = spots(image, rng, record)
        image = blur(image, rng, 0.6, 2.0, record)
        image = lowres(image, rng, 1.8, 4.0, record)
        arr = contrast(np.asarray(image, np.float32), rng, 0.12, 0.45, record)
        if recipe == "combo_clutter":
            arr = gradient(arr, rng, record)
            if rng.random() < 0.5:
                arr = tint(arr, rng, record)
            if rng.random() < 0.25:
                arr = 255 - arr
                record["invert"] = True
        arr = noise(arr, rng, np_rng, record)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)), record


def build_one(job):
    source, target, recipe, seed = job
    with Image.open(source) as image:
        out, record = corrupt(image, recipe, seed)
    out.save(target, optimize=False)
    ratio, local, edge = visual_features(target)
    record.update(aspect=round(ratio, 3), contrast=round(local, 2), edge=round(edge, 2))
    return record


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("data/stress"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    rows = read_rows(train_csv(args.data))
    _, heldout = dataset_split(rows, SPLIT_SEED)
    originals = sorted(heldout)
    random.Random(HALF_SEED).shuffle(originals)
    halves = {"dev": sorted(originals[:len(originals) // 2]),
              "final": sorted(originals[len(originals) // 2:])}
    assert not set(halves["dev"]) & set(halves["final"])
    root = args.data / "train"
    paths = {p.name: p for p in root.rglob("*.png") if p.name in heldout}
    names, weights = zip(*RECIPES.items())
    summary = {}
    for split, ids in halves.items():
        folder = args.out / split
        folder.mkdir(parents=True, exist_ok=True)
        rng = random.Random(MANIFEST_SEEDS[split])
        jobs, meta = [], []
        for name in ids:
            chosen = []
            while len(chosen) < VARIANTS:
                recipe = rng.choices(names, weights)[0]
                if recipe not in chosen:
                    chosen.append(recipe)
            for k, recipe in enumerate(chosen):
                variant = f"{Path(name).stem}__s{k}.png"
                seed = rng.randrange(2 ** 31)
                jobs.append((paths[name], folder / variant, recipe, seed))
                meta.append((variant, name, seed))
        with ProcessPoolExecutor(args.workers) as pool:
            records = list(pool.map(build_one, jobs, chunksize=8))
        manifest = args.out / f"{split}.csv"
        with manifest.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["image", "text", "source", "recipe", "seed", "contrast", "aspect",
                             "params"])
            for (variant, name, seed), record in zip(meta, records):
                writer.writerow([variant, heldout[name], name, record["recipe"], seed,
                                 record["contrast"], record["aspect"], json.dumps(record)])
        digest = hashlib.sha256()
        for variant, _, _ in meta:
            digest.update(variant.encode() + sha256(folder / variant).encode())
        contrasts = [r["contrast"] for r in records]
        bins = {"le_10": sum(c <= 10 for c in contrasts), "10_20": sum(10 < c <= 20 for c in contrasts),
                "20_50": sum(20 < c <= 50 for c in contrasts), "gt_50": sum(c > 50 for c in contrasts)}
        summary[split] = {
            "originals": len(ids), "variants": len(records),
            "manifest_sha256": sha256(manifest), "images_sha256": digest.hexdigest(),
            "recipes": {n: sum(r["recipe"] == n for r in records) for n in names},
            "contrast_q10_q50_q90": [round(float(q), 1) for q in
                                     np.quantile(contrasts, (0.1, 0.5, 0.9))],
            "contrast_bins": bins,
            "aspect_median": round(statistics.median(r["aspect"] for r in records), 2),
            "edge_median": round(statistics.median(r["edge"] for r in records), 2),
        }
    summary["config"] = {"split_seed": SPLIT_SEED, "half_seed": HALF_SEED,
                         "manifest_seeds": MANIFEST_SEEDS, "variants": VARIANTS,
                         "recipes": RECIPES, "generator_sha256": sha256(__file__)}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
