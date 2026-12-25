# Grouped validation 01

Run from Challenge 4. Keep the previous comparison directory with its unchanged train_features.npz, features.py and compare.py. Use the same Python environment as comparison/README.md with CUDA for the CNN. No network access is needed.

1. Run `python grouped_01/prepare.py` to build the train-only spectrogram cache and descriptors.
2. Reuse folds.csv. Only in a fresh directory without that file, run `python grouped_01/groups.py` once. The script refuses to replace a split.
3. Run `python grouped_01/mlp.py` and `python grouped_01/cnn.py`. They may run concurrently. The initial run used start.py to wait for preparation, build folds once and launch mlp.py.
4. After both finish, run `python grouped_01/evaluate.py` then `python grouped_01/verify.py`. Evaluation also supports partial progress. Verification requires all six arms.

## Files

- folds.csv records clip ID, relative training path, labels, proxy group and fold. inputs.npz contains centered normalized spectral fingerprints and rhythm, onset and pitch proxies. mel/ contains cleaned log energies.
- Each candidate NPZ holds one row per clip in folds.csv order for each seed. The last axis contains 5 language then 12 category logits in comparison/compare.py order. The two heads each predict one label because every training row has one category.
- *_bias.npy stores one row per held-out fold. The calibration routine fits on other folds’ held-out logits only, separately per head. Coordinate increments are ±1, ±0.5 and ±0.25. Positive increments that take the prediction count above twice observed support are rejected. This is cross-fitting on existing predictions. The other folds' models can have seen the evaluation fold in training, so fully nested training would be a stronger bias check.
- scores.csv holds fold metrics, summary.csv gives arithmetic means, sample standard deviations and pooled weighted scores, and labels.csv gives pooled per-class F1, support, predictions, group counts and fold coverage. Each fold uses the union of predicted and true classes.
- This is a validation experiment. The generated files contain private training information. No submission weights are produced.

## Interpretation

The proxy split uses labels only to limit train-side merges. The number of groups is a design choice. One source can still be split across groups and distinct sources can be merged. Group counts are not counts of verified independent videos. No test information enters feature extraction or scoring. The DSP quantities are signal proxies, not annotated vowel boundaries or confirmed speech clicks.

N1, N2, CMN and DSP each require three MLP forward passes for one fold's ensemble. N3 requires six and both feature variants. CNN uses one network on seven equally spaced 10-second windows, averaging logits. These are relative inference workloads, not measured end-to-end latencies.
