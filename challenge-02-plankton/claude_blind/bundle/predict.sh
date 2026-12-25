#!/usr/bin/env bash
# Per-image inference. Env: DATA_DIR (contains test/<id>.png), TEST_CSV, WEIGHTS_DIR, OUT_CSV.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
: "${DATA_DIR:?}"; : "${TEST_CSV:?}"; WEIGHTS_DIR="${WEIGHTS_DIR:-$HERE/weights}"; : "${OUT_CSV:?}"
PY="${PYTHON:-python}"
"$PY" "$HERE/src/predict.py" --data_dir "$DATA_DIR" --test_csv "$TEST_CSV" --weights_dir "$WEIGHTS_DIR" --out_csv "$OUT_CSV"
