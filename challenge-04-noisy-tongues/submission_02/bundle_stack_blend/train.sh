#!/bin/bash
# Env: DATA_DIR (train/, train.csv), OUT_DIR, SEED. Offline, from scratch.
# Order reproduces the stages that produced weights/ (see code/grouped_03/README.md):
#  1. code/comparison/features.py            denoised descriptor cache
#  2. code/grouped_01/prepare.py             DSP inputs; folds.csv is the frozen split
#  3. code/grouped_02/cache.py               80-band log-mel cache
#  4. code/grouped_03/segments.py            segment features
#  5. code/grouped_03/pipeline.py            logmel/pcen x-vectors, clip MLPs, stack (+ --cnn for SplitCNN)
#  6. code/submission_01/bundle/train.py     full-data DSP MLPs (dsp0-2)
#  7. code/aug_dsp/features_aug.py 4 then code/aug_dsp/train_full.py   augmented DSP MLPs (dspaug0-2)
#  8. code/trackb/trackb.py <fold> 42 for fold 0..4                    Track B MIL nets (mil_f_42)
# Each script writes into its own folder; copy resulting *.safetensors into $OUT_DIR with the names in weights/.
set -euo pipefail
echo "See header: staged pipeline; scripts use repository-relative paths." >&2
