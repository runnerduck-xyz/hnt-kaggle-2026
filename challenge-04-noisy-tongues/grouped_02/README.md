# grouped_02 experiment

All paths are relative to Challenge 4. The only inputs outside this directory are the frozen grouped_01/folds.csv and grouped_01/DSP.npz, plus the training recordings named in the split. common.py checks the split hash at each process start. The runtime environment uses Python, NumPy, SciPy, pandas, scikit-learn, SoundFile, PyTorch with CUDA, and safetensors. No downloads or pretrained weights.

## Commands and logs

For a clean replay copy only these Python scripts to a new sibling folder and run python -u <folder>/run.py. The launcher refuses to overwrite a run. The original launch used the following sequence on 18 December 2026, local time.

1. python -u grouped_02/cache.py (11:12:22). Decode train audio once, 16 kHz mono, normalized RMS, Hann 25 ms, stride 20 ms, 512-point FFT, 80 triangular mel bands. Store log energy quantized at 1/7 natural log unit in mel.bin, indexed by lengths.npy.
2. python -u grouped_02/run.py started gpu.py and sdc.py in parallel at 11:13:32. The initial SDC run failed on an end-of-clip delta index. run.err records the original launcher exit. Both delta indices are now bounded. The GPU process continued without restart. The updated launcher includes preparation, both branches and follow-up verification.
3. python -u grouped_02/sdc.py restarted at 11:13:49, followed by python -u grouped_02/classical.py at 11:14:11 while GPU training continued. The corrected cache was rebuilt in full.
4. After both branches, python -u grouped_02/after.py runs clicks.py, finish.py and verify.py sequentially with the same Python executable, unbuffered. Each script has a corresponding .log file with timestamp and elapsed seconds from common.py initialization. GPU elapsed times include validation and device contention. Seed 42 applies to all randomized operations. Fixed folds are never regenerated.

## Base models

- The residual TDNN has three dilated residual blocks, attention-weighted mean and standard deviation pooling and a shared 384-dimensional embedding. Two heads use cross-entropy with 0.04 smoothing and weights 0.55/0.45. Each fold starts from random weights. AdamW, weight decay .02, one-cycle peak LR .002, bfloat16 autocast. 60 epochs of 20 batches of 128. Each draw selects a clip with language mass ar/en/es/fr/zu of 30/30/5/30/5 percent then a random 3.2 s span. Gain, smooth EQ, other training clips as background, time and frequency masks, and mixup operate on log-mel features. Validation averages every 50%-overlapping crop plus the end-aligned crop, with no augmentation. net0.npy through net4.npy contain held-out logits, not weights.
- CPU uses 7 CMN cepstra plus SDC 7-1-3-7 on the same 20 ms frame grid. Energy VAD chooses twelve centers, each with 32 consecutive frames. Per fold fit 16-D whitened PCA and codebooks on every 24th sampled training frame. Diagonal 256-component UBM, 12 minibatch K-means epochs then seven EM updates. Baum-Welch statistics and six total-variability EM updates yield 24-D length-normalized i-vectors. Append four language LDA dimensions and fit balanced logistic heads, C=3.
- The 512-unit acoustic vocabulary uses 12 minibatch K-means epochs. TF-IDF unigrams and within-span bigrams feed averaged one-vs-rest SGD logistic classifiers trained for 35 passes. classical0.safetensors through classical4.safetensors hold fold-specific fitted parameters and statistics. No vocabulary, prior, scaler or learned projection is fitted on the held-out fold.

## Analysis

- Step 4 counts isolated broadband peaks in 79-sample windows near periodic speech. The denominator is seconds of detected periodic speech. This acoustic proxy can respond to noise or consonants in many languages. No thresholds were selected from label scores.
- Step 5 keeps network language predictions. A logistic category head uses category logits, language probabilities and the log of the marginal category prior from language probabilities times a smoothed training conditional table. Smoothing strength is ten examples of global category frequency. Each calibration row also excludes its own fold from prior counts.
- Step 6 uses both heads of four sources (residual network, i-vector, acoustic units, previous DSP). Compare with and without log1p of the impulse rate. Each logistic stack fits on four folds of out-of-fold logits with training-only standardization and C=.1. The conditioned model is evaluated separately. This follows the requested cross-fitting scheme. It is not fully nested CV because base fits for other folds can have seen the evaluation fold.
- Scores use the union of observed and predicted labels per head, with one category per clip in this corpus. Big three is the mean of Arabic, English and French per-label F1 using all clips. The separate es/zu fold diagnostics assign zero when both truth and predictions are absent. Use pooled values for those labels. Confusion matrices have true labels in rows. Group IDs approximate sources. Very small rare-class supports and possible shared recordings limit generalization claims.

This directory contains private validation artifacts. It is not a submission bundle.
