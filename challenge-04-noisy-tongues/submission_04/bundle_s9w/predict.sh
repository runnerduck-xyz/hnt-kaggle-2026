#!/bin/bash
# Env: DATA_DIR (contains test/), TEST_CSV, WEIGHTS_DIR, OUT_CSV
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
export SUB02_WEIGHTS="$WEIGHTS_DIR"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
python -u "$HERE/code/submission_02/infer.py" "$TEST_CSV" "$DATA_DIR" "$TMP/logits.npz"
python -u "$HERE/code/aug_dsp/test_logits.py" "$TEST_CSV" "$DATA_DIR" "$WEIGHTS_DIR" "$TMP/aug.npz" dspaug12_
python -u "$HERE/code/trackb/test_logits.py" "$TEST_CSV" "$DATA_DIR" "$WEIGHTS_DIR" "$TMP/trackb.npz" "mil_{f}_42,mil_{f}_44,mil_{f}_45,conE0_{f}_42,conE1_{f}_42,milv2_{f}_43,milmm_{f}_42,milaux_{f}_42,milfocal_{f}_42"
python -u "$HERE/code/trackb/test_logits.py" "$TEST_CSV" "$DATA_DIR" "$WEIGHTS_DIR" "$TMP/trackb_abs.npz" "milabs_{f}_42,milabs_{f}_44"
python -u "$HERE/code/submission_02/assemble.py" "$TMP/logits.npz" stack_blend3_tau_es "$OUT_CSV" "$TMP/aug.npz" "$TMP/trackb.npz" "$TMP/trackb_abs.npz"
