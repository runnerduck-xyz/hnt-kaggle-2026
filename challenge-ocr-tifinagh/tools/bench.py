"""Score one checkpoint on a labeled manifest with batch-1 inference (matches predict).

Usage:
  python tools/bench.py --weights runs/control_e3 --manifest data/stress/dev.csv \
      --images data/stress/dev --out runs/bench/control_e3/stress_dev
  python tools/bench.py --weights runs/control_e3 --manifest runs/audit/validation_reference.csv \
      --images data/train/train --out runs/bench/control_e3/clean

--impl names a module exposing preprocess(path), Recognizer, collate, decode (default: baseline).
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import importlib
import json
from pathlib import Path
import statistics
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

_STATE = {}


def _init(impl, weights, threads):
    import torch
    from safetensors import safe_open
    torch.set_num_threads(threads)
    module = importlib.import_module(impl)
    with safe_open(Path(weights) / "model.safetensors", framework="pt", device="cpu") as handle:
        alphabet = handle.metadata()["alphabet"]
        model = module.Recognizer(len(alphabet) + 1)
        model.load_state_dict({name: handle.get_tensor(name) for name in handle.keys()})
    model.eval()
    _STATE.update(module=module, model=model, alphabet=alphabet, torch=torch)


def _run(item):
    name, path = item
    module, torch = _STATE["module"], _STATE["torch"]
    started = perf_counter()
    strip = module.preprocess(path)
    prep = perf_counter() - started
    with torch.inference_mode():
        images, lengths = module.collate([strip], "cpu")
        text = module.decode(_STATE["model"](images, lengths), lengths, _STATE["alphabet"])[0]
    return name, text, prep, perf_counter() - started


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--impl", default="baseline")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--profiles", type=Path, help="validation_profiles.json for clean slices")
    args = parser.parse_args()

    from competition import write_rows
    from error_breakdown import image_report, summarize

    with args.manifest.open(encoding="utf-8-sig", newline="") as handle:
        meta = {row["image"]: row for row in csv.DictReader(handle)}
    paths = {p.name: p for p in args.images.rglob("*.png") if p.name in meta}
    if missing := meta.keys() - paths.keys():
        raise FileNotFoundError(f"{len(missing)} missing images, e.g. {next(iter(missing))}")
    started = perf_counter()
    with ProcessPoolExecutor(args.workers, initializer=_init,
                             initargs=(args.impl, str(args.weights), args.threads)) as pool:
        results = list(pool.map(_run, sorted(paths.items()), chunksize=4))
    wall = perf_counter() - started
    predictions = {name: text for name, text, _, _ in results}
    args.out.mkdir(parents=True, exist_ok=True)
    write_rows(args.out / "predictions.csv", {n: predictions[n] for n in meta})
    reports = {n: image_report(meta[n]["text"], predictions[n]) for n in meta}
    with (args.out / "per_image.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image", "source", "recipe", "contrast", "score", "cer", "wer", "empty"])
        for n, r in reports.items():
            writer.writerow([n, meta[n].get("source", n), meta[n].get("recipe", "clean"),
                             meta[n].get("contrast", ""), r["score"], r["cer"], r["wer"],
                             int(r["empty"])])
    strip = lambda s: {k: (round(v, 4) if isinstance(v, float) else v)  # noqa: E731
                       for k, v in s.items() if k != "top_confusions"}
    result = {"all": strip(summarize(list(reports.values())))}
    if "recipe" in next(iter(meta.values())):
        for recipe in sorted({row["recipe"] for row in meta.values()}):
            result[f"recipe:{recipe}"] = strip(summarize(
                [reports[n] for n in meta if meta[n]["recipe"] == recipe]))
        for label, low, high in (("contrast_le_10", -1, 10), ("contrast_10_20", 10, 20),
                                 ("contrast_20_50", 20, 50), ("contrast_gt_50", 50, 1e9)):
            result[label] = strip(summarize([reports[n] for n in meta
                                             if low < float(meta[n]["contrast"]) <= high]))
    if args.profiles:
        profiles = json.loads(args.profiles.read_text(encoding="utf-8"))
        for label, test in (("clean_contrast_le_20", lambda c: c <= 20),
                            ("clean_contrast_le_50", lambda c: c <= 50),
                            ("clean_contrast_gt_50", lambda c: c > 50)):
            result[label] = strip(summarize([reports[n] for n in meta if test(profiles[n][1])]))
    result["runtime"] = {
        "images": len(results), "wall_seconds": round(wall, 1), "workers": args.workers,
        "threads_per_worker": args.threads,
        "mean_seconds_per_image_single_worker": round(statistics.mean(t for *_, t in results), 4),
        "mean_preprocess_seconds": round(statistics.mean(p for _, _, p, _ in results), 4),
        "projected_6800_test_seconds": round(wall / len(results) * 6800, 0),
    }
    result["inputs"] = {"weights": str(args.weights), "manifest": str(args.manifest),
                        "impl": args.impl}
    (args.out / "summary.json").write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n",
                                           encoding="utf-8")
    print(json.dumps({k: (v if k in ("runtime", "inputs") else
                          {kk: v[kk] for kk in ("images", "score", "cer", "wer", "empty")
                           if kk in v})
                      for k, v in result.items()}, indent=1))


if __name__ == "__main__":
    main()
