#!/usr/bin/env bash
# Colab (second account's T4): train one final bundle model on all training data, run the
# shuffled/half prediction checks, zip + hash the bundle, copy everything to Drive.
# Needs hnt_code_v5.zip and hnt-2026-plankton.zip in folder D (default: the shared hnt_team_inputs folder).
# Usage: !bash <D>/hnt_nabil_run.sh <config name in runs/configs> [seed]
set -euo pipefail
NAME="$1"; SEED="${2:-0}"
D="${D:-/content/drive/.shortcut-targets-by-id/1w3WiO1yIwl0V_i2ESrw9HfsVq13y9q9v/hnt_team_inputs}"
OUT="${OUT:-/content/drive/.shortcut-targets-by-id/1GpKMaLHs4vLPI193G3x0TdFSik9-rEjH/hnt_results_nabil}"
mkdir -p /content/work "$OUT"
cd /content/work
unzip -oq "$D/${CODE:-hnt_code_v6.zip}"
[ -f data/train.csv ] || unzip -oq "$D/hnt-2026-plankton.zip" -d data
echo "train images: $(ls data/train | wc -l), test images: $(ls data/test | wc -l)"
nvidia-smi -L
sha256sum "$D/${CODE:-hnt_code_v6.zip}"
bash runs/run_final.sh "runs/configs/$NAME.json" "runs/$NAME" "$SEED" 2>&1 | tee "$OUT/${NAME}_s${SEED}.log"
rm -rf "$OUT/${NAME}_s${SEED}"
cp -r "runs/$NAME" "$OUT/${NAME}_s${SEED}"
echo "SAVED $OUT/${NAME}_s${SEED}"
