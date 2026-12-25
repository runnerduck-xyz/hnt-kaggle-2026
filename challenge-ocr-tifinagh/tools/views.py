"""Dump per-view greedy CTC outputs and confidence statistics for a labeled or unlabeled set.

Usage: python tools/views.py --weights runs/control_e3 --manifest data/stress/dev.csv \
          --images data/stress/dev --out runs/views/stress_dev.jsonl
Each view is a rescue config (see rescue.py). Output JSONL: one row per image with, for
each view, text, frames, char_frames, mean_char_logp, min_char_logp, mean_frame_logp.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from itertools import groupby
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

VIEWS = {
    "v0": {},
    "v1": {"denoise": 1, "open": 1},
    "v2": {"denoise": 1, "open": 1, "polarity": "flip"},
    "v3": {"denoise": 1, "open": 1, "denoise_div": 3, "thr": 80},
    "v4": {"denoise": 1, "open": 1, "denoise_div": 3, "thr": 80, "force_lines": 2},
    "v5": {"denoise": 1, "open": 1, "denoise_div": 3, "thr": 80, "force_lines": 3},
    "v6": {"denoise": 1, "open": 1, "denoise_div": 3, "thr": 80, "densest": 1},
}
_S = {}


def _init(weights, threads, keep):
    import torch
    for name in [v for v in VIEWS if v not in keep]:
        del VIEWS[name]
    from safetensors import safe_open
    import baseline
    torch.set_num_threads(threads)
    with safe_open(Path(weights) / "model.safetensors", framework="pt", device="cpu") as handle:
        alphabet = handle.metadata()["alphabet"]
        model = baseline.Recognizer(len(alphabet) + 1)
        model.load_state_dict({n: handle.get_tensor(n) for n in handle.keys()})
    model.eval()
    _S.update(torch=torch, model=model, alphabet=alphabet)


def run_view(strip):
    import baseline
    from competition import normalize
    torch = _S["torch"]
    with torch.inference_mode():
        images, lengths = baseline.collate([strip], "cpu")
        logp = _S["model"](images, lengths).log_softmax(-1)[0, :lengths[0]]
    best, idx = logp.max(-1)
    idx, best = idx.tolist(), best.tolist()
    chars = [p for p, i in zip(best, idx) if i]
    text = normalize("".join(_S["alphabet"][v - 1] for v, _ in groupby(idx) if v))
    return {"text": text, "frames": len(idx), "char_frames": len(chars),
            "mean_char_logp": sum(chars) / len(chars) if chars else None,
            "min_char_logp": min(chars) if chars else None,
            "mean_frame_logp": sum(best) / len(best)}


def _run(item):
    import rescue
    name, path = item
    row = {"image": name}
    for view, cfg in VIEWS.items():
        row[view] = run_view(rescue.preprocess(path, cfg))
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--views", default=",".join(VIEWS))
    args = parser.parse_args()
    with args.manifest.open(encoding="utf-8-sig", newline="") as handle:
        names = [row["image"] for row in csv.DictReader(handle)]
    paths = {p.name: p for p in args.images.rglob("*.png") if p.name in set(names)}
    with ProcessPoolExecutor(args.workers, initializer=_init,
                             initargs=(str(args.weights), args.threads, args.views.split(","))) as pool:
        rows = list(pool.map(_run, [(n, paths[n]) for n in names], chunksize=4))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} rows x {len(VIEWS)} views to {args.out}")


if __name__ == "__main__":
    main()
