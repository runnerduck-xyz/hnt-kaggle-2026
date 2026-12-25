# Challenge 4 — Noisy Tongues: hard constraints (read before every step)

Source: competition rules page (hack-train-the-case-of-the-noisy-tongues-v2).

## Disqualifying if broken
1. **Zero pretrained / external files.** No Whisper, wav2vec2, HuBERT, ECAPA, CLAP, BEATs, PANNs, VoxLingua, timm/HF weights, external LID/ASR, external tokenizers or language models. Model trained from scratch only.
2. **Only provided train data + labels.** No external datasets, no scraping, no finding the source videos.
3. **No test leakage.** No hand-labeling/listening-to-label test clips, no pseudo-labels from test inside the final pipeline (train.sh only sees `train/` + `train.csv`), no SSL pretraining on test audio.
4. **No identifying sources.** Do not cluster test clips by speaker/channel/video to share labels.
5. **Per-clip inference.** `predict.sh` output must be identical when test IDs are shuffled or only half the test files exist. So: no cross-test normalization, no test-set clustering/smoothing, no transductive thresholds. Batch-norm in eval mode; deterministic crops.
6. **Size:** total params <= 900,000,000.
7. **Weights:** `.safetensors` only in `weights/`. No pickles, no `.pt`/`.pkl`/`.npy`/data tables (thresholds/label maps go in code or as safetensors tensors).
8. **Offline reproducible training:** `train.sh` (env DATA_DIR, OUT_DIR, SEED) trains from scratch with no network, twice. Private score must not be far above what it reproduces — so don't submit hand-picked lucky runs; fix seeds, use deterministic ops.
9. **SHA-256 of bundle.zip in every Kaggle submission description.** Keep every submitted bundle.
10. No sharing code/data outside team; no public notebooks/datasets; open-source libraries only with OSI licenses (torch, torchaudio, librosa, numpy, sklearn OK).

## Bundle layout
```
bundle.zip
  train.sh     # DATA_DIR, OUT_DIR, SEED -> writes *.safetensors to OUT_DIR
  predict.sh   # DATA_DIR, TEST_CSV, WEIGHTS_DIR, OUT_CSV
  weights/     # .safetensors only
  src/...
```

## Metric
`0.4 * language_macro_f1 + 0.6 * categories_macro_f1` (macro over union of true+pred labels).
- Every row needs >=1 category (fallback to argmax).
- Tune per-class thresholds on OOF (train-only CV), bake into code/safetensors.
- Rare classes matter equally in macro-F1.

## Validation caution
Train chunks from same source video share labels/speaker/channel. Random K-fold overestimates badly (test = 266 unseen videos). Train IDs are shuffled, so consecutive IDs are NOT groups. Build pseudo-groups by clustering TRAIN clips on channel fingerprint (long-term mean log-mel spectrum + noise floor, cosine sim, agglomerative, constrained to same language+category), then StratifiedGroupKFold. Clustering train-only is fine; never cluster test.

## Hybrid (hand-coded DSP blocks) — allowed
Hand-written signal processing is not pretrained/external data, so it is legal. Rules: block code only, no external corpora/word lists, thresholds tuned on train OOF only, every block per-clip deterministic, any learned constants saved in safetensors or hard-coded in source.
Candidate blocks:
- Front end: spectral-floor denoise (already better for language), energy VAD, drop non-speech frames before language stats.
- Language: rhythm metrics (%V, deltaC, varco, nPVI from vowel/consonant interval estimates) separate stress-timed en/ar from syllable-timed es/fr; click/impulse detector (sharp broadband transients inside speech) for zu; F0 contour stats; speech rate (syllable nuclei per second).
- Category: music ratio (harmonic stability, spectral flux), laughter detector (rhythmic bursts), crowd/cheer noise, number of speakers / turn-taking rate, speech vs silence ratio, engine low-frequency drone, reverb estimate (room vs studio).
Fuse: block features + learned CNN embedding into final head (late fusion, logistic/MLP).
