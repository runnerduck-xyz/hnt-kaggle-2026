#!/usr/bin/env bash
# Train from scratch, offline. Env: DATA_DIR (train/, train.csv), OUT_DIR, SEED.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${DATA_DIR:?}" "${OUT_DIR:?}"
SEED="${SEED:-0}"
python "$HERE/train.py" --data "$DATA_DIR" --out "$OUT_DIR" --seed "$SEED" --config "$HERE/configs/final.json"
