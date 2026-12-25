# Noisy Tongues next phase

Work only in Challenge 4. Claude Code executes and records the runs. Codex reviews the evidence. Read [RULES_GUARD.md](RULES_GUARD.md), [SUBMISSION_GATE.md](SUBMISSION_GATE.md), and the latest entries in [comparisons.md](comparisons.md). Submissions remain on hold. Run experiments only when the competition schedule permits them. Check the actual cutoff and remaining compute before scheduling long work.

## Starting point

- S5 is the public control at **0.58999**. The last supplied leaderboard showed first at **0.77700**. The gap was **18.701 percentage points**, and the target with a five-point margin was **0.82700**. Refresh the official standings when accessible.
- S7 is the leading unsubmitted candidate. Its recorded weighted grouped OOF score was **0.6864**, versus **0.6204** for S6. The **0.7042** score uses the same OOF predictions that selected the final bias. The earlier calibration also reuses base fits across folds. Three correctly predicted Zulu clips drive part of the reported language gain. S6 and S7 assign Zulu to the same five test IDs.
- Stages 1–5, Stage 7 DSP, Stage 8 augmented DSP, and the priors have been reproduced. One of 25 Stage 9 models, `mil_0_42`, also reproduced exactly. Stage 6 and the other 24 Stage 9 models still lack a replay. The rebuilt-weight half-set check used a mix of reproduced and original weights. [Stage 8 log](rebuild_s7/s8/stage8.log) · [Half-set log](rebuild_s7/e2e_s8/half.log)
- S7's archived script would collect 95 safetensors, while the archive contains 92. The extra files are `dspaug0–2`, which S7 inference does not read. Keep the published archive and reference CSV intact. Use a separate candidate directory for any cleanup.

## 1. Run a cheap score audit first

Use saved training OOF logits and the same verified grouped folds. Reproduce S5, S6, and S7 with the official scoring formula. Measure the category-only and language-only effects of tau 0.2 relative to unadjusted S6. Keep the other head fixed in each comparison. Treat these as ablations of an already selected setting.

Report weighted F1, both head scores, errors and predicted counts per class, each fold, and paired uncertainty by proxy group. Show how the language gain changes when each Zulu-containing group is excluded in turn. Keep this as a sensitivity check. If the gain depends on a few clips, prefer the well-supported head changes for future candidates. The existing promotion rule is +0.010 weighted OOF and at least 0.85 paired group-bootstrap probability of gain. A retrospective ablation can rank hypotheses. An untouched group holdout or fully nested base-model fits give stronger confirmation.

## 2. Verify the remaining model families within budget

If the GPU is available, replay one representative Stage 6 member, `logmel_0_42`, with the archived recipe and verified training caches in fresh scratch. Compare safetensors and held-out logits with the originals. Record exact commands, runtime, hashes, tensor differences and any prediction disagreements. Then replay its associated clip head if the dependency inputs match. If time remains, replay one absolute-level Track B member, `milabs_0_42`, since the existing Stage 9 check covered only the centered variant.

Treat these as component checks. Run the full offline rebuild only when measured runtime, verification, and packaging fit the available window. For a revised bundle, align the training output inventory with packaged weights. Skip the two unused Stage 7 x-vector fits and collect only the three 12-view DSP weights after confirming what the predictor reads. Rerun exact CSV parity on the revised bundle. Record any weights that remain unverified.

## 3. Make one category improvement experiment earn the next GPU block

Keep S7 as the local candidate control and S5 as the public control. Start with a Track B pooling ablation. Compare the existing attention pooling with mean-plus-max pooling over the same crop embeddings. Use the same training folds, seeds, crop lengths, update budget, and augmentation. Train the category head with the new pooling. Hold language predictions fixed and compare the new category branch alone and in a blend with weights specified before scoring.

Screen runtime on one fold. Complete all five folds before judging the score. Skip more seed sweeps or broad corruption grids unless the error analysis points to a specific failure they could fix. If the pooling change fails, preserve the current blend. The next category hypothesis should target a specific error, such as news clips misclassified as entertainment, using training-clips-only analysis and a matched comparison. [Research on pooling for weakly labeled audio](https://arxiv.org/abs/1810.09050)

## 4. Check the exact candidate before proposing a submission

Record run IDs, split hashes, seeds, commands, wall time, and held-out results in [comparisons.md](comparisons.md). Use distinct run directories and keep the original archives. Verify offline training coverage, parameter count, allowed labels, all 1,414 CSV IDs, and exact shuffled and 707-clip half-set parity. Record the candidate archive SHA-256 and the remaining submission budget. Follow the team's private end-to-end check before proposing any upload.

Return a short status after each phase with the result, evidence paths, and the next action. At the handoff, give Codex one recommended candidate, the strongest fallback, and the exact unresolved checks. Keep uploads on hold until the user authorizes one.

## Active run — NT8 whole-clip category screen

This section supersedes the experiment order above. S7c scored 0.59054 public, and S5 at 0.58999 remains the fallback. The public target is at least 0.75000, with first place as the goal. Keep the submitted files intact. The 10-second Track B experiment is a separate proposal.

### Model and training

- Build a category-only 2-D CNN from scratch in `nt8/`. Reuse the Track B 80-bin log-mel frontend. Split clips into ordered 4-second windows at 2-second stride and include the tail. Right-pad short clips. Use all windows for evaluation and up to 16 evenly spaced windows per clip during training.
- Use four blocks with 3×3 convolutions, batch normalization, ReLU, and 2×2 max pooling. Set block widths to 32, 64, 96, and 128. Apply global mean pooling within each window. Run a bidirectional GRU with hidden size 64 per direction over the ordered window vectors. Mask padded windows, mean-pool the valid GRU outputs, and use a linear head with one logit per category.
- Use seed 42, AdamW at 0.001, weight decay 0.01, batch size 8 clips, 200 warmup steps, cosine decay, and 2,000 updates per fold. Train with multiclass cross-entropy. Sample uniformly by category, then by proxy group within category, then by clip. Apply training-only gain of ±3 dB and a smooth EQ tilt of ±3 dB across the mel bands. Keep held-out clips clean. Evaluate the fixed final checkpoint.
- Use only provided training clips and labels. Verify `grouped_01/folds.csv` SHA-256 `b2ec71ce3e5c648f6dc1e2d88add5750228d371a6bc4c9db84c3cb36192e5dab`. Keep S7c language predictions fixed.

### 60-minute GPU screen

- Pre-register folds 0 and 4. They bracket the existing S7c fold scores. Time starts at the first training launch, and the 60-minute cap covers both fits and held-out inference. Record elapsed time and steps if the cap interrupts the run. Treat an incomplete screen as inconclusive.
- Compare (1) NT8 category logits alone and (2) the fixed S7c blend with only the seed-42 Track B log-probabilities replaced by NT8 log-softmax. Retain seed 44, seed 45, DSP, MILabs, and the existing S7c prior correction in the blend. The fixed blend is the promotion candidate. Make every comparison on identical held-out IDs, with one category per clip and the same S7c language output.
- Report official weighted score and category macro-F1 per fold and pooled. Also report the three education false-positive counts from entertainment, science_technology, and news_politics. For sensitivity, remove the 29 rare-category proxy groups used by the auxiliary-head audit and compute paired category F1 over the same labels present in remaining truth for both models.
- Advance the fixed blend to folds 1–3 only if weighted score improves on both screen folds, improves by at least 0.010 pooled, and the shared-label category gain remains positive on the sensitivity slice. Freeze the recipe for the remaining folds. Report all-five-fold pooled metrics, grouped uncertainty, and time left for packaging. Record settings, commands, results, and decision in `comparisons.md`. A screen score is not a public-score forecast. Keep submissions on hold.

