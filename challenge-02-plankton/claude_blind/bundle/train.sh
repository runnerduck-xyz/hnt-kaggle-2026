#!/usr/bin/env bash
# Train from scratch (random init, training data only). Env: DATA_DIR, OUT_DIR, SEED (default 0).
#  1. 14-class calibration run on a stratified 80% split (seeded split, fixed in code)
#  2. final run on all 4,800 training images
#  3. class-mean prototypes (TTA penultimate features of each run's own training images)
#  4. threshold = Q-quantile of the max-cosine-to-prototype score on the calibration run's
#     held-out KNOWN images (Q chosen by the simulated open-set validation, see REPORT.md)
# OUT_DIR receives only .safetensors: model.safetensors, prototypes.safetensors, threshold.safetensors.
# Intermediate files go to WORK_DIR (a temp dir by default).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
: "${DATA_DIR:?set DATA_DIR}"; : "${OUT_DIR:?set OUT_DIR}"; SEED="${SEED:-0}"
EPOCHS="${EPOCHS:-50}"; Q="${Q:-0.26}"
WORK_DIR="${WORK_DIR:-$(mktemp -d)}"
PY="${PYTHON:-python}"
mkdir -p "$OUT_DIR"
"$PY" "$HERE/src/train.py" --data_dir "$DATA_DIR" --out_dir "$WORK_DIR/calib" --seed "$SEED" --epochs "$EPOCHS" --val_frac 0.2
"$PY" "$HERE/src/train.py" --data_dir "$DATA_DIR" --out_dir "$WORK_DIR/full"  --seed "$SEED" --epochs "$EPOCHS" --val_frac 0
"$PY" "$HERE/src/protos.py" --run "$WORK_DIR/calib" --data_dir "$DATA_DIR"
"$PY" "$HERE/src/protos.py" --run "$WORK_DIR/full"  --data_dir "$DATA_DIR"
"$PY" "$HERE/src/calibrate.py" --calib_run "$WORK_DIR/calib" --final_run "$WORK_DIR/full" --q "$Q" --out_dir "$OUT_DIR"
cp "$WORK_DIR/full/model.safetensors" "$WORK_DIR/full/prototypes.safetensors" "$OUT_DIR/"
echo "weights written to $OUT_DIR (work files in $WORK_DIR)"
