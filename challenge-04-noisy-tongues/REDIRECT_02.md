# Redirect 02 — do NOT rerun baseline vs denoised as-is

Read RULES_GUARD.md first. Findings from review of `comparison/`:

## Why the current comparison is not trustworthy
- Fold spread is about 0.59–0.75 weighted; denoised vs baseline gap (+0.017) is noise. es=9, zu=5 clips: one clip swings their F1.
- Leakage check: 1-nearest-neighbour on ONLY the 48-band mean log-mel (cosine, no learning) gives 78% same language+category, category macro-F1 0.51, language macro-F1 0.60. The MLP's category score (0.60) is mostly channel/video fingerprint matching. Test = 266 unseen videos, so that part disappears.
- Silent clips: train_1443, train_2005, train_2088 (fr/education, peak ~2e-34). Exclude from training and scoring (handle silence gracefully at predict time: fall back to priors).

## Do this instead
1. **Grouped CV.** Build pseudo-video groups on TRAIN only:
   - fingerprint = per-clip mean log-mel (+ noise-floor percentile per band), centered, L2-normalised;
   - agglomerative clustering, average linkage, cosine distance; only merge clips with identical language+category (connected components at a similarity threshold chains into one giant group — do not use);
   - pick the threshold so the number of groups is plausible (roughly 266 test videos for 1414 chunks, so expect ~500–700 train groups for 3116 chunks);
   - StratifiedGroupKFold(5) on language (or language+category where possible). Fixed seed. Save the group ids to a file and reuse them for every experiment.
2. **Save OOF logits** (not just argmax) for every run.
3. **Imbalance, post hoc:** tune a per-class additive logit bias on grouped OOF logits to maximise macro-F1 (coordinate ascent, few passes). Separate biases for the language and category heads. Bake final biases into code or a safetensors tensor. Guard against predicting a rare class too often: a class absent from test truth still counts as a 0-F1 term in the union.
4. **Imbalance, in training:** class-balanced sampling (sqrt-inverse frequency) plus many random 10–20 s crops per clip; keep loss weights mild. Rare classes are probably 1–2 videos each, so heavy weighting memorises speakers.
5. **Channel-robust features:** per-clip cepstral mean normalisation (CMN) and per-clip mel-band mean removal; keep spectral-floor denoise. Random EQ/gain/noise augmentation in any crop-based model.
6. **Hand-coded blocks (hybrid):** start with language ones (rhythm %V / deltaC / nPVI, syllable rate, click/transient detector for zu, F0 stats). Add them as extra features; measure on grouped CV.
7. Only after steps 1–2 exist, compare baseline vs denoised vs +blocks vs CNN. Report grouped-CV mean and per-fold std, plus per-class F1.

## Still forbidden
No pretrained weights, no external data, no test audio in training or SSL, no clustering/grouping of test clips, no cross-test statistics at predict time. Nothing submitted to Kaggle without the bundle SHA-256 in the description.
