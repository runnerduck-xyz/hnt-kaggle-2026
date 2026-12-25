"""Multi-view inference (R-series): run the recognizer on several preprocessing views of each
image and keep one view's greedy CTC output per image.

Each image is processed alone (batch 1, fixed views, no cross-image state), so the output for an
ID does not depend on which other IDs are requested or their order.

Usage: python infer.py --data DATA --test-csv IDS.csv --weights DIR --output OUT.csv
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby
import json
import os
from pathlib import Path

from competition import normalize, read_rows, write_rows

# Frozen recipes: view configs for rescue.preprocess, the selection weight, and (R2) extra
# forced-line views used only when the raw image is narrow (width / height <= ASPECT_GATE).
VIEWS = {
    "v0": {},
    "v1": {"denoise": 1, "open": 1},
    "v3": {"denoise": 1, "open": 1, "denoise_div": 3, "thr": 80},
}
GATED_VIEWS = {
    "v4": {"denoise": 1, "open": 1, "denoise_div": 3, "thr": 80, "force_lines": 2},
    "v5": {"denoise": 1, "open": 1, "denoise_div": 3, "thr": 80, "force_lines": 3},
}
RECIPES = {"R1": {"gate": None}, "R2": {"gate": 3.5},
           # R3 = R2 plus the densest-band view on every image (arm A, 05:40 CET dev study).
           "R3": {"gate": 3.5, "extra": {"v6": {"denoise": 1, "open": 1, "denoise_div": 3, "thr": 80,
                                                "densest": 1}}}}
# R4 = R3 plus detected-line views: tools/line_detect.py (projection skew + bands) cuts line crops,
# each crop goes through rescue.preprocess with the v1 / v3 config, and the crop strips are joined.
_V6 = RECIPES["R3"]["extra"]
RECIPES["R4"] = {"gate": 3.5, "extra": _V6, "detect": {"d1": VIEWS["v1"], "d3": VIEWS["v3"]}, "dgate": None}
RECIPES["R4g"] = {"gate": 3.5, "extra": _V6, "detect": {"d1": VIEWS["v1"], "d3": VIEWS["v3"]}, "dgate": 3.5}
LENGTH_WEIGHT = 0.2
# Kaggle rejects empty text as null ("Submission contains null values", 2026-12-19 07:25 CET).
# Images that decode empty under every view get this fixed placeholder. It scored 0.913 on the
# 37 R2-blank dev images, against 1.0 for empty (tools/score_blankfb.py study).
FILL_EMPTY = "ⴰ ⴰ ⴰ ⴰ"
_S = {}


def _init(weights, threads, views, gate, detect=None, dgate=None):
    import torch
    from safetensors import safe_open
    from baseline import Recognizer
    torch.set_num_threads(threads)
    torch.backends.cudnn.deterministic = True
    with safe_open(Path(weights) / "model.safetensors", framework="pt", device="cpu") as handle:
        alphabet = handle.metadata()["alphabet"]
        model = Recognizer(len(alphabet) + 1)
        model.load_state_dict({name: handle.get_tensor(name) for name in handle.keys()})
    model.eval()
    _S.update(torch=torch, model=model, alphabet=alphabet, views=views, gate=gate,
              detect=detect or {}, dgate=dgate)


def detected_strips(path, configs):
    import sys
    import numpy as np
    from PIL import Image
    import rescue
    sys.path.insert(0, str(Path(__file__).resolve().parent / "tools"))
    import line_detect
    from baseline import HEIGHT, MAX_WIDTH
    _, crops = line_detect.detect(path)
    if not crops:
        return []
    gap = np.zeros((HEIGHT, 12), dtype=np.uint8)
    out = []
    for config in configs:
        parts = [rescue.preprocess(crop, config) for crop in crops]
        strip = np.concatenate([q for k, part in enumerate(parts) for q in ((gap, part) if k else (part,))], axis=1)
        if strip.shape[1] > MAX_WIDTH:
            strip = np.asarray(Image.fromarray(strip).resize((MAX_WIDTH, HEIGHT), Image.Resampling.BILINEAR))
        out.append(strip)
    return out


def read_view(strip):
    from baseline import collate
    torch = _S["torch"]
    with torch.inference_mode():
        images, lengths = collate([strip], "cpu")
        logp = _S["model"](images, lengths).log_softmax(-1)[0, :lengths[0]]
    best, index = logp.max(-1)
    best, index = best.tolist(), index.tolist()
    chars = [p for p, i in zip(best, index) if i]
    text = normalize("".join(_S["alphabet"][v - 1] for v, _ in groupby(index) if v))
    return text, (sum(chars) / len(chars) if chars else None), len(chars)


def view_value(text, mean_logp, char_frames):
    if not text:
        return float("-inf")
    return mean_logp + LENGTH_WEIGHT * char_frames ** 0.5


def predict_one(item):
    import rescue
    from PIL import Image
    name, path = item
    views = list(_S["views"].values())
    with Image.open(path) as image:
        aspect = image.width / image.height
    if _S["gate"] is not None and aspect <= _S["gate"]:
        views += list(GATED_VIEWS.values())
    strips = [rescue.preprocess(path, config) for config in views]
    if _S["detect"] and (_S["dgate"] is None or aspect <= _S["dgate"]):
        strips += detected_strips(path, list(_S["detect"].values()))
    best, best_value = "", float("-inf")
    for strip in strips:  # list order fixes the tie-break: earlier view wins
        text, mean_logp, chars = read_view(strip)
        value = view_value(text, mean_logp, chars)
        if value > best_value:
            best, best_value = text, value
    return name, best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--test-csv", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=max(1, min(6, (os.cpu_count() or 2) // 2)))
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--recipe", choices=sorted(RECIPES), default="R2")
    parser.add_argument("--no-fill", action="store_true",
                        help="Keep empty predictions empty (development scoring only)")
    parser.add_argument("--views", type=json.loads, default=None,
                        help="Override VIEWS as JSON (development only)")
    args = parser.parse_args()
    from baseline import image_paths
    rows = read_rows(args.test_csv, require_text=False)
    paths = image_paths(args.data, "test", rows)
    views = args.views or {**VIEWS, **RECIPES[args.recipe].get("extra", {})}
    with ProcessPoolExecutor(args.workers, initializer=_init,
                             initargs=(str(args.weights), args.threads, views,
                                       RECIPES[args.recipe]["gate"], RECIPES[args.recipe].get("detect"),
                                       RECIPES[args.recipe].get("dgate"))) as pool:
        predictions = dict(pool.map(predict_one, [(n, paths[n]) for n in rows], chunksize=4))
    if not args.no_fill:
        predictions = {name: text or FILL_EMPTY for name, text in predictions.items()}
    write_rows(args.output, {name: predictions[name] for name in rows})


if __name__ == "__main__":
    main()
