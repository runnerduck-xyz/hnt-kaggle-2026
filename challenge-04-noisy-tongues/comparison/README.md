# Noisy Tongues preprocessing comparison

From Challenge 4, run these in order with Python.

    python comparison/features.py
    python comparison/compare.py
    python comparison/check.py

The local run used NumPy 2.0.1, SciPy 1.17.1, pandas 3.0.5, scikit-learn 1.9.0, PyTorch 2.5.0 and SoundFile 0.14.0 with Opus support. Training runs on CPU. Only train.csv and train/ supply examples.

Both arms use 25 ms windows at 20 ms intervals, 48 mel bands and summary statistics of energy and cepstral changes. The denoised arm subtracts 1.5 times the 20th percentile of each band's energy, retaining at least 10% of each frame's original power per band. The baseline omits this subtraction.

Each arm trains a fresh neural network for each of three seeds on each of five language-stratified folds. Scaling uses the training partition only. The networks share a hidden representation and use inverse-square-root class weights. Predictions average logits across seeds. All observed training rows have one category, so this initial model picks one category.

Read scores.csv for each fold and the pooled out-of-fold score. labels.csv gives per-label F1 and counts. oof.csv contains predictions for held-out training examples only. check.py independently recomputes the pooled score.

Source-video IDs are unavailable. Clips from one recording can appear on both sides of a split, making scores optimistic. Rare labels have very few examples. Treat results as exploratory. This experiment produces no competition submission or final weights. Keep the data and outputs private.
