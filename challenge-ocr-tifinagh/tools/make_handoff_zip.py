"""Pack this project for handoff: code, docs, rules, models, bundles, results, manifests.

Excludes the raw competition images (data/train, data/test), the Kaggle archive, regenerable
stress images (data/stress/<set>/ image folders), and caches. Run from the project root.
Usage: python tools/make_handoff_zip.py OUT.zip
"""

import hashlib
import os
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
EXCLUDE_DIRS = {ROOT / "data/train", ROOT / "data/test", ROOT / "data/stress/dev", ROOT / "data/stress/final",
                ROOT / "data/stress/dev_hard", ROOT / "data/stress/dev_faint"}
EXCLUDE_FILES = {ROOT / "data/hnt-ocr-the-case-of-the-missing-tifinagh.zip"}


def main():
    out = Path(sys.argv[1])
    files = []
    for folder, dirs, names in os.walk(ROOT):
        here = Path(folder)
        dirs[:] = sorted(d for d in dirs if d != "__pycache__" and here / d not in EXCLUDE_DIRS)
        files += [here / n for n in sorted(names) if here / n not in EXCLUDE_FILES and not n.endswith(".pyc")]
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in files:
            archive.write(path, "Challenge OCR/" + path.relative_to(ROOT).as_posix())
    with zipfile.ZipFile(out) as archive:
        bad = archive.testzip()
        count = len(archive.namelist())
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    print(f"{out}  files={count}  bytes={out.stat().st_size}  testzip={'OK' if bad is None else bad}  sha256={digest}")


if __name__ == "__main__":
    main()
