"""Inference-rescue preprocessing variants for the frozen control model.

Exposes preprocess(path), Recognizer, collate, decode so tools/bench.py can use --impl rescue.
Variant knobs come from the RESCUE_CFG environment variable (JSON), e.g.
  RESCUE_CFG='{"denoise": 1, "open": 1, "floor": "adaptive"}'
With an empty config the output matches baseline.preprocess exactly.
"""

import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baseline import HEIGHT, MAX_WIDTH, Recognizer, collate, decode, deskew  # noqa: E402,F401

CFG = json.loads(os.environ.get("RESCUE_CFG", "{}") or "{}")


def noise_sigma(gray):
    """Robust noise estimate from the high-pass residual (MAD of a 3x3 Laplacian-like diff)."""
    arr = np.asarray(gray, dtype=np.float32)
    if arr.shape[0] < 3 or arr.shape[1] < 3:
        return 0.0
    high = arr[1:-1, 1:-1] * 4 - arr[:-2, 1:-1] - arr[2:, 1:-1] - arr[1:-1, :-2] - arr[1:-1, 2:]
    return float(np.median(np.abs(high - np.median(high))) * 1.4826 / np.sqrt(20))


def ink_map(gray, cfg):
    work = gray
    sigma = noise_sigma(gray)
    if cfg.get("denoise"):
        # Median removes speckle; a small Gaussian scaled to measured noise smooths grain.
        work = work.filter(ImageFilter.MedianFilter(3))
        radius = cfg.get("denoise_radius")
        if radius is None:
            radius = float(np.clip(sigma / cfg.get("denoise_div", 4), 0.0, cfg.get("denoise_max", 2.0)))
        if radius > 0.2:
            work = work.filter(ImageFilter.GaussianBlur(radius))
    background = gray.filter(ImageFilter.GaussianBlur(max(6, min(18, gray.height / 9))))
    residual = np.asarray(background, dtype=np.float32) - np.asarray(work, dtype=np.float32)
    tails = np.quantile(residual, (0.02, 0.98))
    flip = -tails[0] > tails[1]
    if cfg.get("polarity") == "flip":
        flip = not flip
    if flip:
        residual = -residual
    if cfg.get("bg") == "close":
        # Morphological background: closing (dark ink) or opening (light ink) with a window
        # wider than strokes follows blocky tiles and steps that a Gaussian smears into edges.
        from scipy import ndimage
        size = int(np.clip(min(gray.size) * cfg.get("bg_frac", 0.15), 5, cfg.get("bg_max", 41))) | 1
        values = np.asarray(work, dtype=np.float32)
        if flip:  # light ink on dark background
            residual = values - ndimage.grey_opening(values, size=(size, size))
        else:
            residual = ndimage.grey_closing(values, size=(size, size)) - values
    contrast = max(cfg.get("min_contrast", 8), np.quantile(residual, cfg.get("contrast_q", 0.98)))
    ink = np.clip(residual / contrast, 0, 1) * 255
    return Image.fromarray(ink.astype(np.uint8)), sigma


def band_mask(pixels, cfg):
    mask = pixels > cfg.get("thr", 60)
    if cfg.get("open"):
        # Morphological opening drops isolated speckle while keeping strokes.
        image = Image.fromarray((mask * 255).astype(np.uint8))
        image = image.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MaxFilter(3))
        mask = np.asarray(image) > 0
    return mask


def suppress_clutter(mask, ink, cfg):
    """Remove filled discs (spots) and long thin strokes (scratches, grid lines).

    Sizes are relative to the median height of mid-sized components, a proxy for glyph height.
    """
    from scipy import ndimage
    labels, count = ndimage.label(mask)
    if count < 3:
        return mask, ink
    boxes = ndimage.find_objects(labels)
    areas = np.bincount(labels.ravel())[1:]
    heights = np.array([b[0].stop - b[0].start for b in boxes])
    widths = np.array([b[1].stop - b[1].start for b in boxes])
    sizable = heights[areas >= 12]
    if not len(sizable):
        return mask, ink
    glyph = float(np.median(sizable))
    fill = areas / np.maximum(1, heights * widths)
    remove = np.zeros(count + 1, dtype=bool)
    if cfg.get("spots"):
        roundish = (np.minimum(heights, widths) / np.maximum(1, np.maximum(heights, widths))) > 0.6
        remove[1:] |= roundish & (fill > cfg.get("spot_fill", 0.6)) & (
            np.maximum(heights, widths) > cfg.get("spot_size", 1.2) * glyph)
    if cfg.get("scratches"):
        span = np.hypot(heights, widths)
        thin = areas / np.maximum(1, span) < cfg.get("scratch_width", 0.25) * glyph
        remove[1:] |= thin & (span > cfg.get("scratch_len", 4.0) * glyph)
    if not remove.any():
        return mask, ink
    dropped = remove[labels]
    dropped = ndimage.binary_dilation(dropped, iterations=2)
    cleaned = np.asarray(ink).copy()
    cleaned[dropped] = 0
    return mask & ~dropped, Image.fromarray(cleaned)


def find_bands(mask, cfg):
    projection = mask.sum(1).astype(np.float32)
    if cfg.get("smooth_rows"):
        k = int(cfg["smooth_rows"])
        projection = np.convolve(projection, np.ones(k) / k, mode="same")
    peak = projection.max() if projection.size else 0
    if cfg.get("floor") == "adaptive":
        base = np.quantile(projection, 0.2)
        floor = max(3, base + cfg.get("floor_frac", 0.25) * (peak - base))
    else:
        floor = max(3, peak * 0.10)
    active = np.flatnonzero(projection >= floor)
    if not len(active):
        return []
    bands = np.split(active, np.flatnonzero(np.diff(active) > cfg.get("gap", 5)) + 1)
    if cfg.get("densest"):
        # Keep only the band with the largest ink mass (clutter-band rescue view).
        kept = [b for b in bands if len(b) >= cfg.get("min_band", 3)] or bands
        return [max(kept, key=lambda b: float(projection[b].sum()))]
    if cfg.get("force_lines"):
        # Treat the vertical extent of all kept bands as k equal-height text lines.
        kept = [b for b in bands if len(b) >= cfg.get("min_band", 3)]
        if kept:
            top, bottom = kept[0][0], kept[-1][-1] + 1
            edges = np.linspace(top, bottom, int(cfg["force_lines"]) + 1).round().astype(int)
            bands = [np.arange(a, b) for a, b in zip(edges[:-1], edges[1:]) if b - a >= 3]
        return bands
    if cfg.get("split_tall"):
        bands = split_tall(bands, projection, mask, cfg)
    return bands


def glyph_height(mask):
    from scipy import ndimage
    labels, count = ndimage.label(mask)
    if count < 3:
        return None
    boxes = ndimage.find_objects(labels)
    areas = np.bincount(labels.ravel())[1:]
    heights = np.array([b[0].stop - b[0].start for b in boxes])
    sizable = heights[areas >= 12]
    return float(np.median(sizable)) if len(sizable) >= 3 else None


def split_tall(bands, projection, mask, cfg):
    """Split bands much taller than one text line at the deepest projection valleys."""
    glyph = glyph_height(mask)
    if not glyph:
        return bands
    ratio = cfg.get("split_ratio", 1.8)
    out = []
    for band in bands:
        pieces = [band]
        while True:
            tallest = max(range(len(pieces)), key=lambda i: len(pieces[i]))
            piece = pieces[tallest]
            if len(piece) <= ratio * glyph * 1.4:
                break
            margin = max(2, int(0.6 * glyph))
            inner = piece[margin:-margin]
            if len(inner) < 3:
                break
            smooth = np.convolve(projection, np.ones(3) / 3, mode="same")[inner]
            cut = inner[int(np.argmin(smooth))]
            if smooth.min() > cfg.get("split_depth", 0.6) * projection[piece].max():
                break  # no real valley: keep merged
            pieces[tallest:tallest + 1] = [piece[piece < cut], piece[piece > cut]]
        out.extend(p for p in pieces if len(p))
    return out


def line_strips(path, cfg=None):
    cfg = CFG if cfg is None else cfg
    if isinstance(path, Image.Image):
        gray = path.convert("L")
    else:
        with Image.open(path) as source:
            gray = source.convert("L")
    if gray.width > 1800:
        gray.thumbnail((1800, 1800), Image.Resampling.LANCZOS)
    ink, _ = ink_map(gray, cfg)
    ink = deskew(ink)
    pixels = np.asarray(ink)
    mask = band_mask(pixels, cfg)
    if cfg.get("spots") or cfg.get("scratches"):
        mask, ink = suppress_clutter(mask, ink, cfg)
    min_height = cfg.get("min_band", 3)
    lines = []
    for band in find_bands(mask, cfg):
        if len(band) < min_height:
            continue
        top, bottom = max(0, band[0] - 5), min(ink.height, band[-1] + 6)
        columns = np.flatnonzero(mask[top:bottom].sum(0) >= 2)
        if len(columns) < 5:
            continue
        left, right = np.quantile(columns, (0.002, 0.998)).astype(int)
        crop = ink.crop((max(0, left - 5), top, min(ink.width, right + 6), bottom))
        width = min(MAX_WIDTH, max(24, round(crop.width * HEIGHT / crop.height)))
        lines.append(np.asarray(crop.resize((width, HEIGHT), Image.Resampling.BILINEAR)))
    if not lines:
        lines = [np.asarray(ink.resize((max(24, min(MAX_WIDTH, ink.width)), HEIGHT)))]
    return lines


def preprocess(path, cfg=None):
    lines = line_strips(path, cfg)
    gap = np.zeros((HEIGHT, 12), dtype=np.uint8)
    strip = np.concatenate([part for index, line in enumerate(lines)
                            for part in ((gap, line) if index else (line,))], axis=1)
    if strip.shape[1] > MAX_WIDTH:
        strip = np.asarray(Image.fromarray(strip).resize((MAX_WIDTH, HEIGHT),
                                                         Image.Resampling.BILINEAR))
    return strip
