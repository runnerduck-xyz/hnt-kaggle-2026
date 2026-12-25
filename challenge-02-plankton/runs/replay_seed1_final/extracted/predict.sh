#!/usr/bin/env bash
# Predict. Env: DATA_DIR (test/), TEST_CSV, WEIGHTS_DIR, OUT_CSV.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${DATA_DIR:?}" "${TEST_CSV:?}" "${WEIGHTS_DIR:?}" "${OUT_CSV:?}"
python "$HERE/predict.py" --data "$DATA_DIR" --test-csv "$TEST_CSV" --weights "$WEIGHTS_DIR" --out "$OUT_CSV"
