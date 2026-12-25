#!/usr/bin/env bash
# Train a final bundle model on all training data, verify predictions, zip and hash the bundle.
# Usage: bash runs/run_final.sh <config.json> <run_dir> [seed]
set -euo pipefail
CFG="$1"; RUN="$2"; SEED="${3:-0}"
cp "$CFG" bundle/configs/final.json
mkdir -p "$RUN"
cp "$CFG" "$RUN/config.json"
DATA_DIR=data OUT_DIR="$RUN/weights" SEED="$SEED" bash bundle/train.sh 2>&1 | grep --line-buffered -v -i warn | tee "$RUN/train_log.txt"
bash runs/check_submission.sh "$RUN" 2>&1 | grep -v -i warn | tee "$RUN/check_log.txt"
python - "$RUN" <<'PY'
import hashlib, pathlib, sys, zipfile
run = pathlib.Path(sys.argv[1]); b = pathlib.Path("bundle")
files = ["train.sh", "predict.sh", "train.py", "predict.py", "common.py", "requirements.txt", "configs/final.json"]
z = run / "bundle.zip"
with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
    for f in files:
        zf.write(b / f, f)
    zf.write(run / "weights/model.safetensors", "weights/model.safetensors")
h = hashlib.sha256(z.read_bytes()).hexdigest()
(run / "bundle.sha256").write_text(f"{h}  bundle.zip\n")
print("bundle sha256", h)
PY
