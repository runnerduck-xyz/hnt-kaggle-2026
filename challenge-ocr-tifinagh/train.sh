#!/usr/bin/env bash
# Full training recipe from random initialization, competition training data only.
# Stage 1: control (baseline.py, 3 epochs, seed-42 fitting split; best epoch by holdout score).
# Stage 2: aug_a  (train_aug.py, warm start, 6 epochs, seed 42, clean 0.35, stack 0.25, lr 5e-4).
# Stage 3: aug_b  (train_aug.py, warm start from aug_a epoch 6, 8 epochs, seed 43, clean 0.30,
#                  stack 0.35, lr 3e-4).
# Stage 4: ft_faint (train_aug.py, warm start from aug_b epoch 8, 3 epochs, seed 45, clean 0.15,
#                  stack 0.55, faint 0.45, lr 1.5e-4).
# Stage 5: ft_faint2 (train_aug.py, warm start from ft_faint epoch 3, 2 epochs, seed 46, clean 0.15,
#                  stack 0.55, faint 0.6, lr 1.5e-4). Final weights = ft_faint2 epoch 2.
# Output: $OUT_DIR/model.safetensors (+ per-stage folders). Set ALL_DATA=1 to fit all rows.
set -euo pipefail
here="$(dirname "$0")"
extra=()
if [ "${ALL_DATA:-0}" = 1 ]; then extra=(--all-data); fi
python "$here/baseline.py" train --data "${DATA_DIR:?}" --output "${OUT_DIR:?}/control" \
    --seed "${SEED:-42}" --epochs 3 "${extra[@]}"
python "$here/train_aug.py" --data "$DATA_DIR" --output "$OUT_DIR/aug_a" --init "$OUT_DIR/control" \
    --epochs 6 --seed "${SEED:-42}" --clean 0.35 --stack 0.25 --lr 5e-4 "${extra[@]}"
python "$here/train_aug.py" --data "$DATA_DIR" --output "$OUT_DIR/aug_b" --init "$OUT_DIR/aug_a/epoch6" \
    --epochs 8 --seed "$(( ${SEED:-42} + 1 ))" --clean 0.30 --stack 0.35 --lr 3e-4 "${extra[@]}"
python "$here/train_aug.py" --data "$DATA_DIR" --output "$OUT_DIR/ft_faint" --init "$OUT_DIR/aug_b/epoch8" \
    --epochs 3 --seed "$(( ${SEED:-42} + 3 ))" --clean 0.15 --stack 0.55 --faint 0.45 --lr 1.5e-4 "${extra[@]}"
python "$here/train_aug.py" --data "$DATA_DIR" --output "$OUT_DIR/ft_faint2" --init "$OUT_DIR/ft_faint/epoch3" \
    --epochs 2 --seed "$(( ${SEED:-42} + 4 ))" --clean 0.15 --stack 0.55 --faint 0.6 --lr 1.5e-4 "${extra[@]}"
cp "$OUT_DIR/ft_faint2/model.safetensors" "$OUT_DIR/model.safetensors"
