#!/bin/bash
# Retrain every weight in weights/ from scratch, offline, from the training data only.
# Env: DATA_DIR (contains train.csv and train/), OUT_DIR (receives *.safetensors), SEED.
# SEED=42 reproduces the published weights; the scripts derive all seeds from fixed
# 42-based values (x-vectors 42/43, DSP MLPs 42-44, Track B 42), so another SEED is ignored
# with a warning. Needs: python with numpy, scipy, pandas, scikit-learn, soundfile, psutil,
# torch (CUDA), safetensors. Runtime on one RTX 3070: roughly 8-10 hours.
#
# Stages (each Python script uses paths relative to a repository-like work folder):
#  1. comparison/features.py        denoised descriptor cache (train_features.npz)
#  2. grouped_01/prepare.py         fingerprints + DSP blocks (inputs.npz)
#  3. grouped_01/groups.py          proxy-video groups and 5 folds (folds.csv, hash checked)
#  4. grouped_01/mlp.py             out-of-fold DSP logits used by the stack (DSP.npz)
#  5. grouped_02/cache.py           80-band log-mel cache (mel.bin, lengths.npy)
#  6. grouped_03/segments.py, pipeline.py   logmel/pcen/cnn x-vectors per fold, clip MLPs, stacks
#  7. submission_01/bundle/train.py full-data DSP MLPs dsp0-2 (STAGE7_DSP_ONLY=1: its two unused x-vectors are skipped)
#  8. aug_dsp/features_aug.py 4 (+8 more views, seed group 2), train_full.py   12-view DSP MLPs dspaug12_0-2 (the 4-view dspaug0-2 fit is not used by predict.sh)
# 10. submission_02/make_priors.py    log class priors for logit adjustment (priors.safetensors)
#  9. trackb/trackb.py <fold> <seed> Track B MIL nets mil_<fold>_<seed>, seeds 42/44/45;
#     trackb/trackb_abs.py <fold> <seed>  absolute-level Track B milabs_<fold>_<seed>, seeds 42/44
set -euo pipefail
: "${DATA_DIR:?set DATA_DIR}" "${OUT_DIR:?set OUT_DIR}"
SEED="${SEED:-42}"
[ "$SEED" = 42 ] || echo "warning: SEED=$SEED ignored; published weights use the fixed 42-based seeds" >&2
HERE="$(cd "$(dirname "$0")" && pwd)"
DATA_DIR="$(cd "$DATA_DIR" && pwd)"
mkdir -p "$OUT_DIR"; OUT_DIR="$(cd "$OUT_DIR" && pwd)"
W="$OUT_DIR/work"
[ ! -e "$W" ] || { echo "work folder $W exists; use a fresh OUT_DIR" >&2; exit 1; }
mkdir -p "$W"
for d in comparison grouped_01 grouped_02 grouped_03 submission_01/bundle aug_dsp trackb; do
  mkdir -p "$W/$d"; cp "$HERE/code/$d/"*.py "$W/$d/"
done
cp "$HERE/code/RULES_GUARD.md" "$W/"; touch "$W/comparisons.md"
# scripts read <work>/data/train.csv and <work>/data/train/*
mkdir -p "$W/data"; cp "$DATA_DIR/train.csv" "$W/data/"
ln -s "$DATA_DIR/train" "$W/data/train" 2>/dev/null || cp -r "$DATA_DIR/train" "$W/data/train"
cd "$W"
export PYTHONHASHSEED=0 FORCE_CNN=1
step() { echo "[$(date +%T)] $*" >&2; }

step 1 features;  python -u comparison/features.py
step 2 prepare;   python -u grouped_01/prepare.py
step 3 groups;    python -u grouped_01/groups.py
echo "b2ec71ce3e5c648f6dc1e2d88add5750228d371a6bc4c9db84c3cb36192e5dab  grouped_01/folds.csv" | sha256sum -c -
step 4 dsp-oof;   python -u grouped_01/mlp.py
step 5 mel-cache; python -u grouped_02/cache.py
[ "${TRAIN_STOP_AFTER:-}" != 5 ] || { step "stopped after stage 5 (test mode)"; exit 0; }
# grouped_03/train.py and trackb.py only check clip order against grouped_02/net.npz
python -c "import numpy as np,pandas as pd; np.savez('grouped_02/net.npz',ids=pd.read_csv('grouped_01/folds.csv').Id.to_numpy(str))"
step 6 grouped_03; python -u grouped_03/segments.py; python -u grouped_03/pipeline.py
step 7 dsp;       STAGE7_DSP_ONLY=1 DATA_DIR="$W/data" OUT_DIR="$W/s01" SEED=42 python -u submission_01/bundle/train.py
step 8 dspaug;    python -u aug_dsp/features_aug.py 4
                  python -u aug_dsp/features_aug.py 8 features_b.npz 2; python -u aug_dsp/train_full.py features.npz features_b.npz --prefix=dspaug12_
step 9 trackb;    for s in 42 44 45; do for f in 0 1 2 3 4; do python -u trackb/trackb.py "$f" "$s"; done; done
                  for s in 42 44; do for f in 0 1 2 3 4; do python -u trackb/trackb_abs.py "$f" "$s"; done; done
                  # S9: six extra 80-band Track B category members (same architecture and front end)
                  for f in 0 1 2 3 4; do python -u trackb/trackb_v2.py "$f" 43; python -u trackb/trackb_mm.py "$f" 42; python -u trackb/trackb_aux.py "$f" 42; python -u trackb/trackb_focal.py "$f" 42; done
                  for f in 0 1 2 3 4; do cp "trackb/mil_${f}_42.safetensors" "trackb/srcA_${f}_42.safetensors"; python -u trackb/trackb_con.py E0 "$f" 42; python -u trackb/trackb_con.py E1 "$f" 42; done

step priors;    python -u "$HERE/code/submission_02/make_priors.py" "$W/data/train.csv" "$OUT_DIR/priors.safetensors"
step collect
for a in logmel pcen cnn; do for f in 0 1 2 3 4; do for s in 42 43; do
  cp "grouped_03/${a}_${f}_${s}.safetensors" "$OUT_DIR/"
  [ "$a" = cnn ] || cp "grouped_03/clip_${a}_${f}_${s}.safetensors" "$OUT_DIR/"
done; done; done
for f in 0 1 2 3 4; do
  cp "grouped_03/extended/language_${f}.safetensors" "$OUT_DIR/stack_language_${f}.safetensors"
  cp "grouped_03/extended/category_${f}.safetensors" "$OUT_DIR/stack_category_${f}.safetensors"
  for s in 42 44 45; do cp "trackb/mil_${f}_${s}.safetensors" "$OUT_DIR/"; done
  for s in 42 44; do cp "trackb/milabs_${f}_${s}.safetensors" "$OUT_DIR/"; done
  for k in conE0_${f}_42 conE1_${f}_42 milv2_${f}_43 milmm_${f}_42 milaux_${f}_42 milfocal_${f}_42; do cp "trackb/${k}.safetensors" "$OUT_DIR/"; done
done
for i in 0 1 2; do cp "s01/dsp${i}.safetensors" "aug_dsp/dspaug12_${i}.safetensors" "$OUT_DIR/"; done
step done "$(ls "$OUT_DIR"/*.safetensors | wc -l) weight files in $OUT_DIR"
