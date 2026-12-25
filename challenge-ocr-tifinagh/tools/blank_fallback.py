"""Empty-output fallback study: relaxed-blank CTC decoding when every R2 view decodes empty.

For an image whose R2 output is empty, each view is re-decoded per frame: emit the best
non-blank class c when logp[c] - logp[blank] > -tau, else blank; then collapse repeats.
Among views, pick by the R2 rule on the relaxed path (mean emitted logp + 0.2*sqrt(count)).
tau = 0 approximates greedy. Output JSONL rows only for R2-empty images, with texts per tau.

Usage: python tools/blank_fallback.py --weights W --manifest M.csv --images DIR --out OUT.jsonl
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

TAUS = [1, 2, 3, 4, 5, 6, 8, 10, 14]
_S = {}


def _init(weights, threads):
    import infer
    infer._init(weights, threads, infer.VIEWS, infer.RECIPES["R2"]["gate"])
    _S.update(infer=infer)


def decode_relaxed(logp, alphabet, tau):
    from competition import normalize
    blank = logp[:, 0]
    best, index = logp[:, 1:].max(-1)
    index = index + 1
    emit = (best - blank) > -tau
    tokens = [int(i) if e else 0 for i, e in zip(index.tolist(), emit.tolist())]
    chosen = [b for b, e in zip(best.tolist(), emit.tolist()) if e]
    text = normalize("".join(alphabet[v - 1] for v, _ in groupby(tokens) if v))
    return text, (sum(chosen) / len(chosen) if chosen else None), len(chosen)


def _run(item):
    import rescue
    from PIL import Image
    from baseline import collate
    infer = _S["infer"]
    S = infer._S
    torch = S["torch"]
    name, path = item
    views = list(S["views"].values())
    with Image.open(path) as image:
        if image.width / image.height <= S["gate"]:
            views += list(infer.GATED_VIEWS.values())
    logps, best, best_value = [], "", float("-inf")
    for config in views:
        strip = rescue.preprocess(path, config)
        with torch.inference_mode():
            images, lengths = collate([strip], "cpu")
            logp = S["model"](images, lengths).log_softmax(-1)[0, :lengths[0]]
        logps.append(logp)
        text, mean, chars = infer.read_view(strip)
        value = infer.view_value(text, mean, chars)
        if value > best_value:
            best, best_value = text, value
    if best:
        return None
    row = {"image": name, "r2": ""}
    for tau in TAUS:
        pick, pick_value = "", float("-inf")
        for logp in logps:
            text, mean, chars = decode_relaxed(logp, S["alphabet"], tau)
            value = infer.view_value(text, mean, chars)
            if value > pick_value:
                pick, pick_value = text, value
        row[f"tau{tau}"] = pick
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with args.manifest.open(encoding="utf-8-sig", newline="") as handle:
        names = [r["image"] for r in csv.DictReader(handle)]
    paths = {p.name: p for p in args.images.rglob("*.png") if p.name in set(names)}
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(args.weights, 1)) as pool:
        rows = [r for r in pool.map(_run, [(n, paths[n]) for n in names], chunksize=4) if r]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{len(rows)} R2-empty images of {len(names)}")


if __name__ == "__main__":
    main()
