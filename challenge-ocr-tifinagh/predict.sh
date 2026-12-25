#!/usr/bin/env bash
set -euo pipefail
python "$(dirname "$0")/infer.py" --data "${DATA_DIR:?}" --test-csv "${TEST_CSV:?}" \
    --weights "${WEIGHTS_DIR:?}" --output "${OUT_CSV:?}"
