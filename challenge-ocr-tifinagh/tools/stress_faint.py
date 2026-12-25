"""Dev-only "faint" probe set for empty-output fallback experiments.

Same composition as tools/stress_hard.py (dev-half originals only, 1-3 stacked lines), but with
contrast loss alpha drawn from 0.04-0.2 and a different seed, so many images defeat the
recognizer. Used only to tune the empty-output fallback; never for training.

Usage: python tools/stress_faint.py --data data --out data/stress
"""

import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import stress  # noqa: E402
import stress_hard  # noqa: E402

_contrast = stress.contrast


def faint_contrast(arr, rng, low, high, record):
    return _contrast(arr, rng, 0.04, 0.2, record)


stress_hard.contrast = faint_contrast
stress_hard.SEED = 404

if __name__ == "__main__":
    original = stress_hard.Path

    # Redirect outputs: dev_hard -> dev_faint (folder, manifest, summary).
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("data/stress"))
    args = parser.parse_args()
    staging = args.out / "_faint_tmp"
    staging.mkdir(parents=True, exist_ok=True)
    (staging / "dev.csv").write_bytes((args.out / "dev.csv").read_bytes())
    sys.argv = [sys.argv[0], "--data", str(args.data), "--out", str(staging)]
    stress_hard.main()
    target = args.out / "dev_faint"
    if target.exists():
        import shutil
        shutil.rmtree(target)
    (staging / "dev_hard").rename(target)
    (staging / "dev_hard.csv").rename(args.out / "dev_faint.csv")
    (staging / "dev_hard_summary.json").rename(args.out / "dev_faint_summary.json")
    (staging / "dev.csv").unlink()
    staging.rmdir()
