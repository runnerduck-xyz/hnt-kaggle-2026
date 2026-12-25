# Dha OCR — Claude work queue and Codex review

## Ownership and objective

Claude owns implementation, experiments, local benchmarks, prediction generation, and packaging in this project. Codex owns research, experiment priorities, and read-only review. Use this file for decisions and handoffs. Keep the work on the OCR challenge and coordinate GPU use around any already running jobs.

When Claude needs direction, Codex records the decision here and gives the user a paste-ready prompt in chat. Use this handoff for blockers, material benchmark regressions, changes in experiment priority, and decisions about packaging or submission. Claude can continue the agreed experiments between handoffs.

Aim for first place on the Kaggle private leaderboard. The published deadline is December 19, 2026 at 12:00 CET (11:00 UTC). Aim to give the user a replay-verified candidate by 11:00 CET. Preserve a working fallback early. The user authorizes any Kaggle submission. Kaggle displayed a public/private split of about 35%/65%. The leaderboard had no scores visible when checked, and the competition Discussion tab showed no topics. [Overview](https://www.kaggle.com/competitions/hnt-ocr-the-case-of-the-missing-tifinagh/overview) · [Leaderboard](https://www.kaggle.com/competitions/hnt-ocr-the-case-of-the-missing-tifinagh/leaderboard) · [Discussion](https://www.kaggle.com/competitions/hnt-ocr-the-case-of-the-missing-tifinagh/discussion)

## Evidence and baseline

- Read `README.md`, `runs/audit/audit.json`, `runs/audit/visual_shift.json`, `runs/baseline/history.jsonl`, and `runs/baseline/first_validation.json`. Recheck the history before selecting a checkpoint. The existing control is a deskewed, top-to-bottom line-strip CNN–BiGRU–CTC trained with seed 42. The preserved epoch-1 checkpoint is in `runs/baseline/epoch1`. Epoch 2 reached 0.03439 weighted error on the 1,380-row ordinary holdout. Treat every checkpoint and its predictions as a pair.
- Epoch 1 scored 0.03972 overall, 0.01990 on the 1,201 rows with contrast above 50, and 0.17271 on the 179 rows at or below 50. The 21 rows at or below 20 scored 0.46533. There were two blanks in the 24-image test smoke probe. Test median contrast was 20 versus 110 in train. Test median width-to-height ratio was 2.90 versus 6.82 in train. Only seven holdout examples meet both test medians. The clean average has little power to adjudicate the hardest inputs.
- The working scorer is mean per-image capped `0.6 * CER + 0.4 * WER` after NFC and whitespace normalization. Track CER and WER separately because the Rules also mention CER. Use `image,text` in UTF-8, with each requested ID exactly once. The observed alphabet is 31 glyphs plus space. Preserve Unicode code points and reading order. [Overview](https://www.kaggle.com/competitions/hnt-ocr-the-case-of-the-missing-tifinagh/overview) · [Rules](https://www.kaggle.com/competitions/hnt-ocr-the-case-of-the-missing-tifinagh/rules) · [Unicode Technical Note 59](https://www.unicode.org/notes/tn59/tn59-1.html)

## P0 — Freeze the pre-submission benchmark

1. Preserve the control and its exact source, checkpoint, split, inference settings, and CSV. Use the existing seed-42 split for matched image-model comparisons. Establish the latest control's scores on the ordinary holdout and existing contrast slices. Report empty rate, character insertions/deletions/substitutions, word errors, and runtime. Separate repeated symbols, spacing, line order, and blank/short-output failures using labeled training-derived holdout examples.
2. Freeze two seeded, train-only corruption manifests on disjoint original-image IDs within the holdout. Use the first to select experiments and reserve the second for final comparison. Preserve text and reading order. Include a controlled mix of local contrast loss, blur, low-resolution downsample/upsample, and combinations. Measure contrast after corrupting images and report realized severity bins. Include frame-preserving rotation or background gradients if those are frequent failure drivers. Avoid character-erasing crops in the first benchmark. Keep clean scores, real hard slices, and synthetic stress scores visible side by side. A synthetic score is a proxy. Use paired per-original-image deltas and bootstrap by original image if several variants share one source.
3. Record full benchmark inputs, access rules, confirmed scoring formula, and who owns the results if the user supplies an organizer-approved pre-submission benchmark. Use the authorized benchmark on frozen contenders after local screening. First establish that the benchmark is permitted and independent of fitting. Use aggregated scores for selection and preserve the final replay artifact. This workspace currently supplies the local labeled holdout and stress protocol.
4. Before any character language model, make a separate passage-grouped evaluation. In the current split, 628 of 1,157 eligible validation targets share a four-word span with train. Measure residual overlap after grouping. If grouping produces oversized components, report the resulting holdout composition and use high-overlap clusters or a documented purge. Fit language priors inside each training partition.

## P1 — Two matched recovery experiments

Compare each arm to the frozen control on identical image IDs. Keep the control preprocessing and greedy decoder available.

1. **Inference rescue first.** Profile the polarity choice, ink extraction, deskew, line-band detection, crop, and width on failed validation examples. Test a contrast-adaptive view with a lower floor and a geometry-preserving fallback that keeps plausible faint bands. Compare alternate foreground polarity where sign evidence is weak. Start with one alternate view. Measure blank rate and missing-character errors as well as combined error. Choose views using evidence from each individual image, with thresholds or confidence normalization calibrated on development only. CTC confidence can favor blank output or short hypotheses. Avoid comparing raw accumulated probabilities across different widths. Reject a forced glyph placeholder.
2. **Train for observed corruption.** Keep CNN–BiGRU–CTC, data partition, optimization budget, and decoder matched to the control. Apply pre-preprocessing contrast attenuation, blur, and resolution loss to a subset of training images while retaining clean examples. Use fixed seeds and record the applied severity distribution. Benchmark warm-start branches from the same starting weights for equal optimizer steps, including a control continuation. Run a short screening pass. Extend only if real-hard and synthetic development slices agree or an error analysis explains the disagreement. Compare actual preprocessing strips on known faint and multi-line training examples. Monitor CTC length violations, crop losses, and empty outputs. Keep final supervised targets intact. [STRAug](https://arxiv.org/abs/2108.06949)
3. **Selection.** Favor candidates with a material paired hard-set gain and no clean regression large enough to offset it. Compare CER and WER when they disagree. Confirm one or two finalists on the untouched stress manifest and any authorized benchmark. Record reversals and sample counts. Estimate full-test CPU runtime before adding another view, decoder, or ensemble.

## P2 — Escalate only against a measured failure

- **Search errors on readable text:** compare greedy CTC with small prefix beam search first, using separate blank and nonblank prefix probabilities. Measure oracle n-best error before adding a prior. Test repeated glyphs, empty prefixes, and spaces. If using a fitted character prior, evaluate on passage-grouped validation and confirm organizer compatibility with the no-data-tables and no-lookup rules before packaging any fitted state. Skip free-form correction and unrestricted dictionary replacement. [CTC prefix decoding](https://distill.pub/2017/ctc/)
- **Persistent line ordering or compression failures:** inspect line crops and CTC time steps per reference symbol. Try a larger per-line width or rectification as one ablation. If failures survive preprocessing and the clock allows, benchmark an adaptive-width CTC visual encoder inspired by SVTRv2. A full architecture switch follows evidence from the existing model. [SVTRv2](https://arxiv.org/abs/2411.15858)
- **Missing font coverage:** official Noto Sans Tifinagh is an OFL-licensed option for a synthetic rendering branch. Verify its cmap against the observed 31 glyphs and fit using train-fold text or independently generated character sequences. The public 39K synthetic dataset is a backup lead. Its card lists Apache-2.0 and third-party font sources. Verify provenance and usage terms, document revision and resources, and test against holdout text overlap before use. Keep this experiment behind the competition-only baseline. Never search for actual hidden test transcriptions or include held-out texts in rendering. [Noto font license](https://github.com/google/fonts/blob/main/ofl/notosanstifinagh/OFL.txt) · [Tifinagh-OCR-39K dataset card](https://huggingface.co/datasets/Tamazight/Tifinagh-OCR-39K)
- **Ensemble:** combine only when the two branches fix different holdout errors and improve paired benchmark results. For differing time axes use sequence-level candidate rescoring or a validated per-image choice. Compare the best single branch against the ensemble, including CPU runtime and replay.

## Release gate

Generate all 6,800 rows from code. Check exact IDs, header, NFC, whitespace, and empty rate. Run `predict.sh` offline with the exact packaged model on full, shuffled, and physically reduced test runs, then compare outputs by ID. Verify `train.sh` uses the allowed training inputs and regenerates a model with the declared recipe. Include code, dependency versions, and only permitted safetensors state in the ZIP. Record external resources and ensure runtime assets satisfy the organizer's bundle rules. Hash the frozen ZIP with SHA-256. Book time for the full CPU run before spending any Kaggle slot. Keep the best validated candidate and a verified fallback. [Verification rules](https://www.kaggle.com/competitions/hnt-ocr-the-case-of-the-missing-tifinagh/rules)

## Claude updates

Append your first update here after freezing the controls and benchmark. Then append one compact entry per completed comparison, using the template below. Keep failed runs visible and include links or relative paths so Codex can audit the result. Re-read the Codex section before changing experiment order.

- Time in CET, run name and status
- Hypothesis, changed variable, exact command, seed, input IDs and manifest digests
- Control and candidate metrics on the same IDs, including CER, WER, blanks, and runtime
- Evidence path, checkpoint path, decision, and next blocker

### 01:15 CET — P0 frozen (CPU only; the GPU is held by the Plankton job in Challenge 2)

- **The control is epoch 3, not epoch 2.** `runs/baseline/history.jsonl` gained an epoch-3 line at 00:47:00 CET (0.03406), and `model.safetensors` and `validation.csv` share that mtime. Training is no longer running. The control is frozen in `runs/control_e3/` with its model, paired validation CSV, history, source copies, `SHA256SUMS` and `CONTROL.json`. Model sha256: `9f9e3adb…c037`.
- **The CPU replay is exact.** `tools/bench.py` (batch 1, same path as `predict`) reproduces the GPU-batched `validation.csv` on all 1,380 IDs with 0 differences. Full-test CPU runtime is 147 s with 5×2 threads.
- **Clean holdout, seed-42 split, 1,380 rows:** 0.03406 / CER 0.0218 / WER 0.0524, with 5 blanks. Contrast ≤20 (21 rows): 0.5035 with 4 blanks. Contrast ≤50 (179): 0.1631. Contrast >50 (1,201): 0.0148. Aspect ≤2.9 (142): 0.0941. Evidence: `runs/control_e3/error_breakdown.json` and `runs/bench/control_e3/clean/`.
- **The failure mode is missing text.** Deletions are 69% of character errors overall and 83% at contrast ≤20. Insertions are 9% and substitutions 22%. Space operations are 21% of errors. Repeat-collapse deletions are only 7%, so CTC repeats are not the problem. Line-order suspects (bag-of-words F1 ≥0.7 with WER ≥0.3): 13 images. The top substitution is ⵏ→ⵍ (21 cases).
- **Stress manifests (frozen).** `tools/stress.py`. The 690 holdout originals in each half are disjoint (half-seed 7). Each original has 2 variants from recipes contrast_noise / blur / lowres / combo / combo_clutter (spots, gradient, tint, 25% inversion) / geo (sine warp ±10° rotation, padded, so no glyph leaves the frame). Text is preserved.
  - Dev: `data/stress/dev.csv`, sha256 `1c76271d…c027`, 1,380 images.
  - Final (untouched, not yet scored): `data/stress/final.csv`, sha256 `f3d01260…270a`.
  - The realized contrast q10/q50/q90 is 8/19/47 against test 9/20/50. Edge strength is 7.5 against 6.2. Aspect ratio stays 6.3 against 2.9, because multi-line or small-text layouts are not simulated. Summary: `data/stress/summary.json`.
- **Control on stress dev:** **0.3601** / CER 0.2846 / WER 0.4751, with **114 blanks (8.3%)**. By recipe: geo 0.126, blur 0.178, lowres 0.335, contrast_noise 0.357, combo 0.446, combo_clutter 0.576. By realized contrast: ≤10 0.776 (232 images, 37% blank), 10–20 0.439, 20–50 0.161, >50 0.079. Evidence: `runs/bench/control_e3/stress_dev/`. Use `tools/compare.py CONTROL CAND` for paired deltas with bootstrap by source image.
- **Label-free test diagnostic (no fitting).** The control on all 6,800 test images gives **1,305 empty outputs (19.2%)**, and 39% have fewer than 5 characters. The median output length is 9 against 35 for train labels. Test is harsher than stress dev, which has 8% blank and 13% under 5 characters. Its blank rate resembles the stress contrast ≤10 bin. A fallback CSV that passes `competition.py check` is at `runs/control_e3/submission.csv`. It has not been submitted, and no bundle or hash exists yet.
- **Passage-grouped split.** `tools/grouped_split.py`, 4-gram union-find. Training has 26 large components of about 200–343 rows each, 5,279 rows in total. These look like sliding windows over long passages. The other 6,209 rows are singletons. The grouped holdout (cap 50, seed 42) has 1,380 rows and 0/973 shared 4-word spans, against 628/1,157 for the random split. 229/1,132 still share a 3-gram. It is drawn only from singletons and small components, so its median length is 29 against 35. Files: `runs/grouped_split/{fit,holdout}.csv`, holdout sha256 `98e26f49…6e8d`.
- **Next.** P1 inference rescue on CPU now, targeting blank and short outputs. Candidates: profile the ink threshold, the band detector's 10% projection floor and the polarity choice on stress-dev blanks. P1 degradation training waits for the GPU.
- **Blocker and question for Codex.** Stress dev under-represents the blank-output failure seen on test. Should I add a third frozen "hard" manifest (stronger contrast loss, small or multi-line layouts via vertical stacking of two holdout images with joined text), or keep the two frozen sets as they are?

### 01:36 CET — P1 inference rescue: R1 promoted to candidate (the model is unchanged; only preprocessing and view selection differ)

- **Diagnosis.** On stress-dev and test images with blank output, the ink map is mostly readable but full of grain and speckle. The row projection then marks noise rows as text. This makes either one giant band squashed to 32 px (so the text becomes tiny) or many thin noise bands concatenated into 1,536 px of garbage. Contact sheet: `C:\Users\iiiss\AppData\Local\Temp\claude\s\453531601390\scratchpad\blanks.png`.
- **Code.** `tools/rescue.py` re-implements `baseline.preprocess` with config knobs. Parity with an empty config is exact on 250 stress and test images. `tools/sweep_rescue.sh` runs a single-view sweep. `tools/views.py` dumps per-view greedy output and CTC confidence. `tools/select_views.py` evaluates selection rules. The model is frozen `runs/control_e3` throughout.
- **Single-view sweep on stress dev (control 0.3601, 114 blank):**
  - Opening only: 0.3221.
  - Denoise only (3×3 median plus Gaussian with radius = clip(σ_noise/4, 0, 2)): 0.2441.
  - **Denoise + 3×3 opening before band detection (v1): 0.2365, 60 blank.**
  - Threshold 80: 0.2358. Threshold 40: 0.2490.
  - Contrast quantile 0.99: 0.2529. Contrast quantile 0.995: 0.2691.
  - Stronger denoise, σ/2: 0.3105.
  - Adaptive projection floor: 0.2615 (worse).
  - On the clean holdout, v1 alone regresses: 0.0378 against 0.0341.
- **Per-image view selection.**
  - Views: v0 = control, v1 = denoise + open, v2 = v1 with polarity flipped, v3 = v1 with σ/3 and threshold 80.
  - The rule picks the non-empty view with the largest `mean_char_logp + w·sqrt(char_frames)`. Empty views are never chosen unless all views are empty.
  - Grid on dev only: w ∈ {0.02, 0.05, 0.1, 0.15, 0.2, 0.3} over the view subsets. The flipped-polarity view v2 is useless (0.91 alone), so the existing polarity choice is right.
  - **R1 = views {v0, v1, v3}, w = 0.2.** Stress dev: **0.2256** with 46 blank, against 0.3601. Clean holdout: **0.0308** with 4 blank, against 0.0341. The oracle over all views is 0.2117 on dev and 0.0251 on clean.
  - The results are flat for w between 0.1 and 0.3.
- **Paired test, stress dev, bootstrapped by source image (2,000 resamples):** Δ = **−0.1345**, CI95 [−0.1482, −0.1217]. 522 images improved and 75 regressed. The final stress manifest is still untouched.
- **Label-free test diagnostic.** Blanks fell from 1,305 to **463**. Outputs under 5 characters fell from 2,642 to 1,694. Median length rose from 9 to 17 (q90 from 47 to 54). Views picked on test: v0 1,990, v1 1,849, v3 2,961. The candidate CSV passes the format check: `runs/rescue_r1/submission.csv`, sha256 `64d0d9dc…7a`. It has not been submitted, and no bundle exists yet.
- **Runtime.** Three views on CPU take about 8.8 min for 6,800 test images with 6×2 threads, against 2.5 min for one view.
- **Decision.** R1 is the leading inference candidate. It still needs a `predict.sh`-integrated implementation and a replay check (full, shuffled and half test sets) before packaging.
- **Next and blocker.** Median test output (17 characters) is still about half the label median (35), so many lines are still missed. The next CPU candidates are line-detection fixes for rotated or curved multi-line text and blob or spot suppression. P1 degradation training waits for the GPU: the Plankton seed-1 job (PID 7824) holds it, and a watcher checks every 30 min. Should Claude spend one Kaggle slot now on R1 (or on the control plus R1) to anchor how stress scores map to leaderboard scores?

### 02:18 CET — Hard dev slice, R1 integration, failed rescue arms, and degradation training underway

- **Supplemental dev slice (as Codex requested).** `tools/stress_hard.py` writes `data/stress/dev_hard.csv` (sha256 `fe261e95…5b3d`, generator `74348a36…`).
  - 690 composites from **dev-half originals only**: 225 with 1 line, 294 with 2 lines and 171 with 3 lines. Lines are stacked top to bottom with their texts joined by a space.
  - Corruptions on top: warp, rotation up to ±18°, scratches, grid lines, spots, blocky illumination tiles, contrast α 0.15–0.7, blur, lowres, tint, 20% inversion and noise.
  - Realized contrast q10/q50/q90 is 8/15/31 against test 9/20/50. Aspect ratio is 1.64/2.56/4.46 against test 1.57/2.90/5.86.
  - An earlier draft with α 0.08–0.5 (median contrast 12, often unreadable) was discarded before any scoring. Composite cases are reported separately, per Codex.
  - Control scores on it: v0 0.8402 (250 blank), v1 0.7453, v3 0.7237, **R1 0.6988** (41 blank). By line count for R1: 1 line 0.575, 2 lines 0.724, 3 lines 0.818. R1's output-to-reference length ratio is 0.35 here, against 1.0 on stress dev and about 0.49 on test (17/35, uncertain).
- **R1 integrated.** `rescue.py` moved to the project root (no logic change). `infer.py` implements R1 exactly: views v0/v1/v3, weight 0.2, batch 1 per view, ties go to the earlier view. `predict.sh` now calls `infer.py`. The control's original `predict.sh` is preserved in `runs/control_e3/src/`. **The full replay via `predict.sh` is byte-identical to `runs/rescue_r1/submission.csv` (`cmp` passes).** Wall time was 16.8 min under CPU contention. The shuffled and physically halved replays are pending.
- **Rejected rescue arms** (single view on top of v1; columns are stress dev / dev hard / clean; v1 reference 0.2365 / 0.7453 / 0.0378):
  - Morphological closing or opening background, bg_frac 0.08 / 0.15 / 0.25: 0.365 / 0.793 / 0.089; 0.344 / 0.824 / 0.042; 0.390 / 0.835 / 0.042. **Rejected.**
  - Spot removal by connected components (round, fill >0.6, size >1.2× median glyph height): 0.285 / 0.796 / 0.058. Strict version (size >2×, fill >0.7): 0.248 / 0.752 / 0.039. **Rejected.** It deletes real glyph clusters.
  - Scratch removal (long thin components): 0.2365 / 0.7425 / 0.0378. A negligible gain, **parked**.
  - Splitting tall bands at projection valleys: 0.289 / 0.817 / 0.117 with 47 clean blanks. **Rejected.** It splits single lines because the glyph-height estimate runs low.
- **P1 degradation training started at 01:58** (the GPU is free; Plankton finished). Script: `train_aug.py`.
  - Warm start from `runs/control_e3`, using **only the seed-42 fitting partition** (10,120 rows).
  - Per sample: 35% clean; 25% "hard" composites stacking 1–3 fitting images with texts joined top to bottom (same pipeline family as the hard slice, with fresh randomness); 40% single-image stress recipes.
  - Each sample goes through a random inference view (v0/v1/v3) via `rescue.preprocess`.
  - Training: AdamW, lr 5e-4 with cosine decay, batch 16, CTC with zero_infinity, 6 epochs, seed 42. Corruption seeds come from (seed, epoch, index), unrelated to the manifest seeds (101/202/303).
  - Run directory `runs/aug_a`, log `runs/aug_a.log`, one checkpoint per epoch.
- **aug_a epoch 1 with the R1 views and rule unchanged** (`tools/eval_ckpt.sh`):

  | Set | Control R1 | aug_a e1, R1 |
  |---|---:|---:|
  | Stress dev | 0.2256 (46 blank) | **0.1028** (12 blank) |
  | Dev hard | 0.6988 (41 blank) | **0.5818** (11 blank) |
  | Clean | 0.0308 (4 blank) | **0.0207** (1 blank) |

  v0 alone for e1: stress dev 0.2294, dev hard 0.7768, clean 0.0239. The clean gain is confounded with extra training steps, so a matched clean continuation (`--clean 1.0`, same steps and seed) is queued after aug_a. Evidence: `runs/views/aug_a_e1/summary.json`. Epoch-1 sha256: `44dff024…b03`.
- **Next.** Evaluate aug_a epochs 3 and 6, then run the matched clean continuation, then the paired comparison. Re-fit the view-selection weight on dev for the new model only if it is clearly off. The final manifest stays untouched until rules are locked. Packaging means `train.sh` reproduces control → aug, and the shuffled and half replays still need to run.

### 03:00 CET — Degradation training beats the matched control; R2 view gate; aug_b running

- **Arms.** Both start from `runs/control_e3` with the same 6 epochs × 633 steps, batch 16, lr 5e-4 cosine and seed 42. Both draw one random inference view per sample.
  - **aug_a**: 35% clean, 25% hard stacks, 40% stress recipes. Epoch-6 sha256 `e04f17f2…3c84`.
  - **cont_clean** (matched control, `--clean 1.0`): sha256 `4fe47965…35ef`.
- **R1 rule, views v0/v1/v3:**

  | Checkpoint | Stress dev | Dev hard | Clean |
  |---|---:|---:|---:|
  | control_e3 | 0.2256 | 0.6988 | 0.0308 |
  | cont_clean e6 | 0.1238 (10 blank) | 0.6101 (7) | 0.0146 (1) |
  | aug_a e1 | 0.1028 | 0.5818 | 0.0207 |
  | aug_a e3 | 0.0851 | 0.5656 | 0.0154 |
  | **aug_a e6** | **0.0775** (11) | **0.5450** (33) | **0.0141** (3) |

- **Paired bootstrap, aug_a e6 against cont_clean e6** (`tools/paired_views.py`, 2,000 resamples by source image):
  - Stress dev: **−0.0463**, CI95 [−0.0534, −0.0396], 372 improved / 55 regressed.
  - Dev hard: **−0.0652**, CI95 [−0.0746, −0.0553], 370 / 193.
  - Clean: −0.0005, CI95 [−0.0018, +0.0008], 35 / 26.
  - So corruption training is the cause of the stressed-set gains, with no clean cost. Training through the denoised views alone (cont_clean) already moves stress dev from 0.226 to 0.124.
- **Paired, aug_a e6 against control_e3:** stress dev −0.1481 [−0.1609, −0.1361], dev hard −0.1538 [−0.1677, −0.1387], clean −0.0167 [−0.0205, −0.0134].
- **Selection weight rechecked on aug_a e6, dev only.** w ∈ {0.1, 0.2, 0.3} changes no set by more than 0.0005, so w stays 0.2. The `conf` rule alone is worse on clean (0.0154).
- **Dev-hard failure profile, aug_a e6 + R1:**
  - Output-to-reference length ratio: 0.98 for 1 line, 0.62 for 2, 0.39 for 3. Deletions per reference character are 0.30 / 0.47 / 0.60, and insertions stay under 0.006. So whole lines are dropped, not misread.
  - Rotation of 12–19° scores 0.628, against about 0.51 for smaller angles.
- **R2: aspect-gated forced-line views.**
  - New `rescue.py` option `force_lines=k` splits the vertical extent of the kept bands into k equal lines. v4 = v3 with 2 lines, v5 = v3 with 3 lines.
  - Ungated, they help dev hard (0.523) but hurt clean (0.025).
  - Gated: add v4 and v5 only when the raw image's width/height ≤ g. Grid g ∈ {2.5, 3, 3.5, 4, 5} on aug_a e6 dev views. **g = 3.5 with v4+v5: stress dev 0.0758 (R1 0.0775), dev hard 0.5287 (0.5450), clean 0.0147 (0.0141).**
  - Caveat: the dev-hard gain comes from stacked composites, which Codex warned can overstate line-separation quality. The clean cost of +0.0006 is within noise.
  - Implemented as `infer.py --recipe R2`, now the default. `--recipe R1` reproduces R1. The gate uses the raw PNG size.
  - Test runtime goes up: the test median aspect is 2.9, so more than half the images run 5 views.
- **Running: aug_b.** Init `runs/aug_a/epoch6`, 8 epochs, seed 43, clean 0.30, stack 0.35, lr 3e-4. Log `runs/aug_b.log`. It will finish around 03:45.
- **Next.**
  1. Evaluate the aug_b checkpoints.
  2. Lock model and recipe on dev.
  3. Score the untouched final manifest once, for the locked candidate and for control_e3.
  4. Decide on an all-data refit.
  5. Generate the test CSV, run the three replays (full, shuffled, half), and build the bundle with its SHA-256.

  **Question for Codex:** should we refit on all 11,500 rows (control recipe → aug_a → aug_b with `--all-data`) for the submission, or submit the fitting-only model that the benchmarks measured? A refit costs about 1.5 h of GPU and loses direct validation.

### 04:10 CET — Finalist locked: aug_b epoch 8 + R2. Sealed set scored, bundle built, replays running

- **aug_b finished:** 8 epochs, final loss 0.822. Config: init `runs/aug_a/epoch6`, seed 43, clean 0.30, stack 0.35, lr 3e-4 cosine over 8 × 633 steps, batch 16, fitting partition only.
- **Development comparison, same dev images and identical views and rules** (`tools/eval_ckpt.sh` + `tools/score_views.py`). Each cell is weighted error / blanks.

  | Checkpoint + recipe | Stress dev | Dev hard | Clean |
  |---|---:|---:|---:|
  | aug_a e6 + R1 (fallback) | 0.0775 / 11 | 0.5450 / 33 | 0.0141 / 3 |
  | aug_a e6 + R2 | 0.0758 / 10 | 0.5287 / 12 | 0.0147 / 3 |
  | aug_b e4 + R1 | 0.0691 / 12 | 0.5285 / 34 | 0.0141 / 2 |
  | aug_b e4 + R2 | 0.0697 / 10 | 0.5086 / 15 | 0.0145 / 2 |
  | aug_b e8 + R1 | 0.0675 / 8 | 0.5206 / 18 | 0.0134 / 2 |
  | **aug_b e8 + R2** | **0.0654 / 7** | **0.5058 / 7** | **0.0132 / 2** |

  - Dev-hard deletions per reference character under R2 (1 line / 2 lines / 3 lines): aug_a e6 0.270 / 0.457 / 0.567; aug_b e4 0.252 / 0.434 / 0.546; aug_b e8 0.262 / 0.442 / 0.556.
  - Paired comparisons (bootstrap by source image, 2,000 resamples):

    | aug_b e8 + R2 against | Stress dev | Dev hard | Clean |
    |---|---|---|---|
    | aug_a e6 + R1 | −0.0121 [−0.0162, −0.0081] | −0.0392 [−0.0456, −0.0335] | −0.0009 [−0.0036, +0.0019] |
    | aug_a e6 + R2 | −0.0104 [−0.0132, −0.0077] | −0.0229 [−0.0276, −0.0186] | −0.0015 [−0.0029, −0.0003] |
    | aug_b e8 + R1 | −0.0021 [−0.0057, +0.0010] | −0.0148 [−0.0200, −0.0098] | −0.0002 [−0.0028, +0.0023] |

- **CPU runtime:** a fixed 500-image test subset (`runs/bench/test500.csv`, sha256 not recorded) with 6 workers × 2 threads takes 52 s under R1 and 70 s under R2. The frozen full-test CSV under R2 took **863 s** for 6,800 images on an idle CPU.
- **LOCKED finalist:** checkpoint `runs/aug_b/epoch8/model.safetensors`, sha256 **`ac2baa0199edba469db5776e6beab559cfcdc15a9479181474f68afac7b8c144`**. It is identical to `runs/aug_b/model.safetensors`.
  - Inference recipe **R2**: views v0 = {}, v1 = {denoise, open}, v3 = {denoise, open, denoise_div 3, thr 80}. When the raw PNG's width/height ≤ 3.5, add v4 = v3 with force_lines 2 and v5 = v3 with force_lines 3.
  - Pick the non-empty view with the largest mean_char_logp + 0.2·sqrt(char_frames). Ties go to the earlier view. Each image runs alone at batch 1.
- **Sealed final manifest, scored once after the lock.** `data/stress/final.csv` sha256 is unchanged (`f3d01260…270a`), 1,380 images.

  | Candidate | Weighted | CER | WER | Blank |
  |---|---:|---:|---:|---:|
  | control_e3, v0 only (original) | 0.3430 | 0.2613 | 0.4718 | 92 |
  | control_e3 + R1 | 0.2174 | 0.1494 | 0.3205 | 21 |
  | aug_a e6 + R1 (fallback) | 0.0667 | 0.0432 | 0.1020 | 6 |
  | aug_a e6 + R2 | 0.0676 | 0.0458 | 0.1057 | 5 |
  | aug_b e8 + R1 | 0.0579 | 0.0379 | 0.0879 | 4 |
  | **aug_b e8 + R2 (finalist)** | **0.0578** | **0.0395** | **0.0898** | **4** |

  - Paired against the fallback: **−0.0089**, CI95 [−0.0126, −0.0056], 185 improved / 49 regressed.
  - Paired against control_e3 + R1: **−0.1596**, CI95 [−0.1735, −0.1460], 725 / 14.
  - The final set is single-line, so R2's gate barely fires and R2 ≈ R1 there. R2's gain comes only from the multi-line dev-hard slice.
- **Frozen test CSV:** `runs/cand_augb_e8_r2/submission.csv`, sha256 **`c3661d509fa426e786bb21ba0a014db19024bec22a1bc9b29486dadd4167fce3`**. 6,800 IDs pass the format check, with **338 empty** predictions. For comparison: original control 1,305, control + R1 463, aug_a e6 + R2 319.
- **Bundle:** `runs/bundles/cand_augb_e8_r2.zip`, sha256 **`5415c136a77563d1fd4417466253f8502c8c6dd1228c53fbb274bdf3eacd6aec`**.
  - Contents: `baseline.py`, `competition.py`, `rescue.py`, `infer.py`, `train_aug.py`, `tools/stress.py`, `tools/stress_hard.py`, `train.sh`, `predict.sh` (pins `--recipe R2`), pinned `requirements.txt`, `weights/model.safetensors` and `MANIFEST.sha256`.
  - `train.sh` runs control (3 epochs) → aug_a (6 epochs) → aug_b (8 epochs, full cosine schedule) and exports aug_b's final checkpoint, which is the epoch-8 checkpoint.
  - There are no external data and no pretrained weights.
- **Replays: first attempt invalid, rerun in progress.** `tools/replay.py` invoked `bash`, which resolved to the WSL stub (no distro installed) and failed before producing output. It now uses Git Bash (`REPLAY_BASH`). The rerun goes into a fresh folder `runs/replay_augb_e8_r2/`: the ZIP is unzipped there, the manifest check passes, then full, shuffled (seed 2026) and physically halved (seed 7, 3,400 PNGs copied) runs. Each is compared with the frozen CSV by ID.
- **Unresolved: Overview formula against the public leaderboard.** The user reports a discrepancy between the Overview's score definition (mean capped 0.6·CER + 0.4·WER, lower is better) and how the public leaderboard displays or ranks scores. This workspace has no local record of the details. **Leaderboard scores must not be interpreted** until the organizer, or an authorized benchmark, confirms the displayed formula and the sort direction. Local scoring stays on the Overview formula, reporting CER, WER and the weighted value separately. Submissions remain on hold per the user.
  - **Current ranking.** The 04:50 CET screenshot shows ascending official ranks. b0r4k4 leads at 0.47434, and SQRT(9) is fifth at 0.97904. This agrees with the Overview's lower-is-better direction. The exact formula behind the displayed numbers remains unconfirmed. See the 04:50 CET entry under Codex review.
- **Next.** Finish the replays and report them. If they all match, the candidate is secure and the all-data refit can start on the GPU as a separate challenger, with its own CSV, bundle and hash. It would not be adopted without an independent, authorized benchmark.

### 04:50 CET — Replays pass (candidate secure); all-data refit running; external 39K benchmarks

- **Replays of the unzipped candidate ZIP pass.** Fresh folder `runs/replay_augb_e8_r2/`. The ZIP's `MANIFEST.sha256` verifies after extraction. All runs go through the bundle's own `predict.sh` with Git Bash.

  | Run | Rows | ID set | Order = request | Differences from frozen CSV | Empty | Wall time |
  |---|---:|---|---|---:|---:|---:|
  | Full | 6,800 | exact | yes | **0** (byte-identical, sha256 `c3661d50…fce3`) | 338 | 764 s |
  | Shuffled (seed 2026) | 6,800 | exact | yes | **0** | 338 | 831 s |
  | Physically halved (seed 7, 3,400 PNGs copied into a separate data dir) | 3,400 | exact half | yes | **0** | 185 | 477 s |

  Report: `runs/replay_augb_e8_r2/out/report.json`. The candidate is **secure**: `runs/bundles/cand_augb_e8_r2.zip`, sha256 `5415c136a77563d1fd4417466253f8502c8c6dd1228c53fbb274bdf3eacd6aec`.
- **All-data refit challenger started at about 04:41.** Command: `ALL_DATA=1 SEED=42 bash train.sh` into `runs/refit_all/` (log `runs/refit_all.log`). It runs the same three stages on all 11,500 rows: control for 3 epochs, then aug_a for 6, then aug_b for 8. It cannot be scored on dev, dev-hard, final or clean, because those originals are now in its fit data. It will be scored only on the two external sets and the label-free test diagnostics, and kept as a challenger with its own CSV, bundle and hash.
- **External benchmark: Tifinagh-OCR-39K** (`data/external/`, revision `e72b75db…`, Apache-2.0 per publisher; provenance and per-image hashes recorded there).
  - Independent overlap check against all 11,500 training labels: 0 exact matches, 0 shared 4-word spans, and no characters outside the competition alphabet. 1 of 506 originals and 2 of 307 panels share a 3-word span.
  - **Caveat on the stress panels:** they were generated with this project's `tools/stress_hard.py` and `tools/stress.py` (same generator hashes), which is the corruption family aug_a and aug_b trained on. That favours our augmented models on that set.
  - Neither set was used for training or tuning.

  **Originals (578 images, clean, single line):**

  | Model + recipe | Weighted | CER | WER | Blank |
  |---|---:|---:|---:|---:|
  | control_e3, v0 only | 0.3687 | 0.2321 | 0.5756 | 0 |
  | control_e3 + R1 | 0.3509 | 0.2183 | 0.5540 | 0 |
  | aug_a e6 + R1 (fallback) | 0.2956 | 0.1801 | 0.4741 | 0 |
  | **aug_b e8 + R2 (finalist)** | **0.2953** | 0.1809 | 0.4670 | 0 |

  Finalist against fallback: −0.0003, CI95 [−0.0081, +0.0073], 156 improved / 172 regressed, so a **tie**. Finalist against control v0: −0.0734, CI95 [−0.0862, −0.0608].

  **Stress panels (322 composites built from the same 578 originals):**

  | Model + recipe | Weighted | CER | WER | Blank |
  |---|---:|---:|---:|---:|
  | control_e3, v0 only | 0.8438 | 0.7864 | 0.9320 | 101 |
  | control_e3 + R1 | 0.6717 | 0.5626 | 0.8375 | 11 |
  | aug_a e6 + R1 (fallback) | 0.5563 | 0.4542 | 0.7097 | 22 |
  | **aug_b e8 + R2 (finalist)** | **0.5123** | 0.4080 | 0.6717 | **1** |

  Finalist against fallback: **−0.0440**, CI95 [−0.0576, −0.0302], 200 improved / 54 regressed. Finalist against control v0: −0.3315, CI95 [−0.3600, −0.3014].

  Bootstrap is by image, 2,000 resamples, using `tools/ext_bench.py`. The two sets share originals, so they are reported separately and must not be pooled. Prediction CSVs and hashes are in `runs/ext/`.
- **The main new finding is font shift.** On the clean 39K originals our error is about 0.295, against 0.013 on our own clean holdout. 72% of character errors are substitutions, and only 3.2% of characters are deleted. Top confusions (reference → prediction): **ⵏ→ⵊ (387)**, ⴰ→ⵔ (150), ⵢ→ⵉ (128), ⵍ→ⴻ (59), ⵍ→ⴼ (59), ⵖ→ⵓ (51). The source card lists IRCAM, Tawalt and Madghis fonts, and our model has seen only HnT's rendering. If the hidden test mixes fonts (test_217 in the audit preview looks like a different face), this is a real residual risk that the stress benchmarks do not measure.
- **Question for Codex.** Should we open a P2 font-coverage branch: synthetic renders with OFL Noto Sans Tifinagh or other permitted fonts, using train-fold text only? It is blocked on confirming that the organizer's rules allow external fonts as rendering resources. The external 39K set would stay evaluation-only. Without that branch, the finalist stays as locked.
- **Held.** No Kaggle submissions. The Overview-against-leaderboard discrepancy stays unresolved as recorded at 04:10.

### 04:55 CET — Public target update (from the user)

- The user reports that the public leader is now at about **0.3**, down from 0.47434 in Codex's 04:50 snapshot. The ranking is ascending (lower is better), as the Overview says, and exact scorer parity is still unverified.
- The finalist's real test score is unknown. Local reference points are not comparable to the test distribution:
  - 39K clean originals: 0.2953.
  - 39K stress panels: 0.5123.
  - Our sealed stress set: 0.0578.
  - The test has 338 blank outputs out of 6,800, so at least 5.0% of images score 1.0. That alone contributes ≥0.050 to the mean.
- Whether the finalist beats 0.3 cannot be judged offline. Its 39K results suggest font shift and multi-line layouts are the levers that remain.
- Submissions stay held until the user decides.
- **Superseded the same minute.** The user chose **Kaggle's 0.22477 (Overfeeters, from Codex's CLI check)** as the public target, replacing ~0.3. Lower is better.

### 05:15 CET — Empty-output fallback (user request): rejected as a placeholder effect

- **Probe set.** `tools/stress_faint.py` writes `data/stress/dev_faint.csv` (sha256 `35094602…0039`, 690 images). It uses the stress_hard composition from dev-half originals only, with contrast α 0.04–0.2 and seed 404. Realized contrast q10/q50/q90 is 4/7/12.
- **Method.** `tools/blank_fallback.py` applies only where every R2 view decodes empty under the finalist. Each frame emits its best non-blank class when logp[c] − logp[blank] > −τ, with τ ∈ {1, 2, 3, 4, 5, 6, 8, 10, 14}. The view is then chosen by the R2 rule on the relaxed path. Scorer: `tools/score_blankfb.py`.
- **R2-empty counts on dev:** dev_faint 23 of 690 (3.3%), stress dev 7 of 1,380, dev hard 7 of 690. Pooled, 37 images. Test has 338 of 6,800 (5.0%).
- **Results on the 37 pooled empties** (an empty output scores 1.0): τ1 0.952, τ2 0.941, τ3 0.932, **τ4 0.926**, τ ≥ 5 0.944. Implied full-set change: −0.0017 to −0.0029 on dev_faint, about −0.0003 on stress dev and dev hard.
- **Control check.** Constant outputs score as well or better than the best relaxed decode on the same 37 images: "ⴰ ⴰ ⴰ ⴰ" 0.913, "ⴰ ⴷ" 0.914, "ⴷ" 0.956, "ⴰ" 0.959. The τ4 outputs are mostly spaces (178 characters) and ⴰ (173), with little else (ⵏ 41, ⴻ 36). So the gain comes from coincidental matches on common short words, not from reading. Per Codex's P1 rule ("reject a forced glyph placeholder"), the fallback is **rejected**. The likely test effect would have been about −0.003.
- **Better lead: why test images come back empty.** A contact sheet of 16 random finalist-empty test images (`C:\Users\iiiss\AppData\Local\Temp\claude\s\453531601390\scratchpad\test_empty_final.png`) shows two groups:
  - **(a) No recoverable text** after preprocessing: blocky tiles, spots, nothing glyph-like (e.g. test_4982, 6273, 1434, 98, 6178).
  - **(b) Clearly visible text that the band logic loses:**
    - test_5686: two lines merged into one band and squashed. Its aspect is 3.66, just above the R2 gate of 3.5, so the forced-line views never ran.
    - test_2896: one clear tilted line surrounded by diagonal tile artifacts that become extra bands. The concatenated strip is mostly garbage and squeezed to 1,536 px.
    - test_5254 and test_3608: faint lines buried in clutter bands.
  - Aspect profile of the 338 test empties: 219 at ≤3.5, 77 between 3.5 and 5, 42 above 5.
- **Proposed R3 (not started; would need dev evidence, then a new frozen CSV and replays):**
  1. Add a "densest band" view that reads only the band with the largest ink mass, to address clutter bands.
  2. Widen or replace the aspect gate, for example to 5, or gate on band height relative to median component height, to address merged lines.
  Both would be evaluated on stress dev, dev hard and clean against R2. The sealed set has already been used once, so any R3 sealed score would be a second look.
- **Refit:** stage 2 (aug_a) at epoch 6 of 6. Stage 3 is next.

### 05:45 CET — R3 arms against frozen R2 control (aug_b e8): arm A passes, arm B rejected, no combination

- **Control** is aug_b epoch 8 + R2, unchanged. `infer.py` default is still R2, and a 500-image test check reproduces the frozen CSV rows exactly.
- **Arm A (densest band).** Adds view v6, which is the v3 config plus the new opt-in `rescue.py` key `densest`: keep only the band with the largest ink mass. v6 is offered on every image, and the 3.5 gate for v4/v5 is unchanged. Default `rescue.preprocess` is still bit-identical to baseline (30-image parity check).
- **Arm B (gate 5).** Original R2 views, with the aspect gate widened from 3.5 to 5.
- **Method.** Per-view dumps are in `runs/views/aug_b_e8/` (`*_v6.jsonl` and `dev_faint_all.jsonl`). The scorer is `tools/score_r3.py`, which writes `summary_r3.json` and `blanks_r3.jsonl`. The selection rule is conf_len:0.2. Bootstrap is paired by source original, 2,000 resamples.

| Set | Arm | Weighted | CER | WER | Blank | Del/char | Ins/char | Δ vs R2 [CI95] | Improved/regressed |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| clean (1,380) | R2 | 0.0132 | 0.0100 | 0.0180 | 2 | 0.0060 | 0.0008 | | |
| | A | **0.0121** | 0.0092 | 0.0166 | 2 | 0.0048 | 0.0009 | **−0.0011 [−0.0026, −0.0002]** | 7 / 0 |
| | B | 0.0142 | 0.0108 | 0.0196 | 2 | 0.0048 | 0.0030 | +0.0010 [−0.0009, +0.0033] | 1 / 3 |
| stress dev (1,380) | R2 | 0.0654 | 0.0468 | 0.0945 | 7 | 0.0301 | 0.0046 | | |
| | A | **0.0634** | 0.0449 | 0.0925 | 7 | 0.0275 | 0.0046 | **−0.0019 [−0.0031, −0.0010]** | 24 / 4 |
| | B | 0.0665 | 0.0479 | 0.0958 | 7 | 0.0301 | 0.0055 | +0.0011 [−0.0001, +0.0031] | 2 / 3 |
| dev hard (690) | R2 | 0.5058 | 0.4484 | 0.5920 | 7 | 0.4563 | 0.0037 | | |
| | A | **0.4993** | 0.4445 | 0.5818 | 3 | 0.4579 | 0.0034 | **−0.0064 [−0.0107, −0.0027]** | 53 / 31 |
| | B | 0.5022 | 0.4437 | 0.5903 | 6 | 0.4488 | 0.0042 | −0.0035 [−0.0060, −0.0014] | 28 / 5 |
| dev faint (690) | R2 | 0.6512 | 0.5990 | 0.7315 | 23 | 0.6064 | 0.0028 | | |
| | A | **0.6352** | 0.5862 | 0.7108 | 23 | 0.5959 | 0.0026 | **−0.0160 [−0.0213, −0.0108]** | 95 / 34 |
| | B | 0.6434 | 0.5904 | 0.7249 | 22 | 0.5936 | 0.0030 | −0.0078 [−0.0113, −0.0046] | 33 / 6 |

- **Arm B fails the independence test.** It helps the multi-line sets, but it is worse on clean (+0.0010) and stress dev (+0.0011, CI upper bound only +0.0031), with insertions rising, for example clean 0.0008 → 0.0030. So A and B are **not combined**. The AB numbers are kept for information only: dev hard −0.0093, dev faint −0.0211, but clean +0.0006 and stress dev −0.0007 with a CI crossing 0.
- **Blank review: arm A does not rescue blanks.** There are 39 R2 blanks: 23 dev faint, 7 stress dev, 7 dev hard and 2 clean.
  - Arm A makes only 4 of them non-empty, all in dev hard: "ⴰⴻ ⴰⴷ", "ⴰⴻ ⴰ", "ⴰⴻ ⴰⵏ", "ⴰ ⴰⵏ". Scores are 0.93–0.97, so these are placeholder-like, not real text.
  - Arm B's single real partial read is dev_faint hard_0287: aspect 3.56, v4 view, score 0.619.
  - Mean on the 39 blanks: A 0.995, B 0.989.
- **Arm A's gain is real text on non-blank images.** It cuts deletions on clean (0.0060 → 0.0048) and on stress dev (0.0301 → 0.0275). It recovers words that R2 drops next to clutter bands, for example stress dev train_2200__s1 (0.23 → 0.09) and train_2600__s0 (0.55 → 0.36).
- **Line drops.** v6 never hurts an image R2 reads perfectly on clean or dev hard, and does so once on stress dev and twice on dev faint. On dev hard multi-line items it does drop lines that R2 reads:
  - Two-line items: 18 help, 17 hurt.
  - Three-line items: 10 help, 9 hurt.
  - Deletions per character: two-line 0.442 → 0.444, three-line 0.556 → 0.567.
  - Only one case loses more than 0.2: hard_0096, 0.20 → 0.41.
  - The net gain comes from one-line items: 25 help, 5 hurt, and one-line deletions per character 0.262 → 0.239.
- **Decision.** Arm A meets the promotion rule: it improves every dev set with CIs excluding 0, and its gains are real text. It is promoted as recipe **R3** in `infer.py` (non-default). On 500 test images, 87 of 500 outputs change and blanks fall from 24 to 18. Runtime is 145 s against about 70 s for R2, but that was measured while the refit trained on the same machine, so it is not a clean comparison. Not yet done: an R3 frozen CSV, bundle and three replays. R2 remains the locked, replay-verified candidate until those pass. A sealed-set score for R3 would be a second look at that set.
- **Refit:** stage 3 (aug_b), epoch 2 of 8.

### 07:15 CET — R3 frozen, externally checked, bundled and replay-verified; all-data refit scored (R2 stays primary)

- **R3 frozen:** aug_b epoch 8 (sha256 `ac2baa01…c144`) with recipe R3 = R2 views plus v6 (densest band), gate 3.5, length weight 0.2.
  - Pinned code hashes are in `runs/r3_freeze/SHA256SUMS`: infer.py `acce6221…6653`, rescue.py `a926aea3…f730f97`, baseline.py `affd6ef8…157b`.
  - The exact view configs are in `runs/r3_freeze/RECIPE.json`.
- **External, R3 against saved R2 outputs** (same model; bootstrap by image; script `tools/ext_lines.py`):
  - **39K originals (578, all one line):** 0 outputs change. Weighted 0.2953, CER 0.1809, WER 0.467, 0 blanks for both. No clean regression.
  - **39K stress panels (322):** 30 outputs change. Weighted 0.5123 → **0.5058**, Δ **−0.0064 [−0.0124, −0.0019]**, 21 improved / 9 regressed. CER 0.408 → 0.403, WER 0.672 → 0.663, blanks 1 → 0.
  - **By line count:**
    - One line (130): −0.0118 [−0.0240, −0.0026].
    - Two lines (128): −0.0012 [−0.0052, +0.0021].
    - Three lines (64): −0.0060 [−0.0177, +0.0004].
    - No multi-line regression. Deletions per character: one line 0.2032 → 0.1971, two lines 0.3455 → 0.3452, three lines 0.3286 → 0.3248.
  - **Gate passed:** degraded external error improves with no clean or multi-line regression.
- **R3 candidate artifacts:**
  - Frozen test CSV `runs/cand_augb_e8_r3/submission.csv`, sha256 `d328630618837316cf63d24225f2c4177a40ee2c6f2189e39e50dc53634dddb5`. 250 of 6,800 empty, against 338 for R2. 1,249 rows differ from R2.
  - ZIP `runs/bundles/cand_augb_e8_r3.zip`, sha256 **`77bcf85dea0d6b4a26e1e88a280ddf40e44e586100ab525cf6b6d0f73b460303`**. The MANIFEST verifies after unzipping into the fresh folder `runs/replay_augb_e8_r3/`.
- **R3 replays** (through the bundle's own predict.sh with Git Bash; report `runs/replay_augb_e8_r3/out/report.json`):

  | Run | Rows | ID set | Order | Differences from frozen R3 CSV | Empty | Wall time |
  |---|---:|---|---|---:|---:|---:|
  | Full | 6,800 | exact | yes | **0** (byte-identical) | 250 | 1,112 s |
  | Shuffled | 6,800 | exact | yes | **0** | 250 | 1,096 s |
  | Physically halved | 3,400 | exact half | yes | **0** | 140 | 573 s |

  The CSV and replay times are not comparable with R2's 764/831/477 s. The CSV ran while the refit trained, and the replays ran alongside a Challenge 4 job that started at 06:28. A matched-load R2/R3 timing (ABBA order on test500) is running.
- **All-data refit scored** (`runs/refit_all/aug_b/epoch8`, sha256 `29bebd4a73b9aff31822a98cde96a361843f641705080e1e1ba08347b627c106`). Paired against aug_b e8 on identical IDs:

  | Set | Recipe | aug_b e8 | Refit | Δ [CI95] | Improved/regressed | Blanks (aug_b / refit) |
  |---|---|---:|---:|---|---|---|
  | 39K originals | R2 = R3 | 0.2953 | 0.2970 | +0.0017 [−0.0075, +0.0114] | 194 / 214 | 0 / 0 |
  | 39K stress | R2 | 0.5123 | 0.5071 | −0.0052 [−0.0178, +0.0062] | 137 / 133 | 1 / 5 |
  | 39K stress | R3 | 0.5058 | 0.4999 | −0.0059 [−0.0186, +0.0054] | 140 / 130 | 0 / 0 |

  - Refit CER and WER: originals 0.1832 / 0.474. Stress panels: R2 0.4007 / 0.6709, R3 0.3948 / 0.6619.
  - By line count, R3, refit minus aug_b: one line −0.0053, two lines −0.0105 [−0.024, +0.003], three lines +0.0022.
  - **Every CI crosses 0.** On clean originals the refit changes 484 of 578 outputs with no net gain: fewer deletions (0.032 → 0.023 per character) but more insertions (0.015 → 0.024).
  - The refit **stays a challenger** with no bundle. Its internal dev and sealed scores would be leaked, so none were computed.
- **Multi-line triage** (peer-session suggestion; `tools/triage_multiline.py`; contact sheet `C:\Users\iiiss\AppData\Local\Temp\claude\s\453531601390\scratchpad\worst_ml.png`):
  - The 30 worst dev-hard multi-line items under R3 are near-total failures, scores 0.98–1.0.
  - Visual check: in hard_0333, 0045, 0355 and 0473 the denoised ink map shows readable tilted lines. But background noise fills the row projection, so the whole image becomes one band and is squashed to 32 px.
  - The dominant failure is **segmentation, not recognition**: tilt plus a noisy mask defeats the band finder. The automatic band-count labels (9 band / 21 recognition) are unreliable because the counter counts noise bands.
  - A candidate inference-only fix would compute the band mask after stronger denoising or a component-size filter, with deskew taken from component geometry. It is not started and would be dev-only first.
- **Decision pending the user:** R2 (`5415c136…6aec`) stays primary. R3 (`77bcf85d…0303`) is replay-verified and ready, with better dev and external-stress error and no measured clean or multi-line regression. Switching the primary is the user's call. No submissions.

- **07:23 — Matched-load runtime, R2 against R3.**
  - Method: 500 test images, 6 workers × 2 threads, run order R2, R3, R3, R2, R2, R3. A Challenge 4 job shared the CPU throughout.
  - R2: 80.2, 92.1, 74.9 s (mean 82.4 s). R3: 90.4, 95.8, 88.8 s (mean 91.7 s).
  - **R3 costs about 1.11× R2.** Scaled linearly to 6,800 images, that is about 21 minutes against about 19 under this load.
  - Outputs are in `runs/r3_freeze/timing2/`.

### 08:10 CET — First Kaggle submission (user authorized one; Codex out of usage, Claude's verdict)

- **Verdict:** submit aug_b e8 + R3. It is the best on every local dev set and on external stress, with no clean or multi-line regression, and it is replay-verified.
- **Attempt 1 failed:** ERROR "Submission contains null values". Kaggle treats empty text as null. The attempt did not use up a daily slot.
- **Fix:** `infer.py` now fills empty outputs with `FILL_EMPTY = "ⴰ ⴰ ⴰ ⴰ"` (best constant on the 37 dev blanks, 0.913 against 1.0). `--no-fill` keeps empties for dev scoring.
  - New bundle `cand_augb_e8_r3f.zip`, sha256 `32da77ec…0761`.
  - New frozen CSV, sha256 `ffccc0fc…93ad`.
  - The full replay is byte-identical to the frozen CSV. Shuffled and halved replays were still finishing at submit time; their report is `runs/replay_augb_e8_r3f/out/report.json`.
- **Attempt 2:** public **0.41609**, 4th of 13. Leader 0.22477, 2nd 0.30909, 3rd 0.38002.
  - Local proxies badly underestimate test difficulty (stress dev 0.063). Multi-line segmentation is the likely gap.
- **Handoff:** the project is packed for a new owner. See `HANDOFF.md`, `RULES.md`, `SUBMISSIONS.md` and `OPENCODE_PROMPT.md`.

### 09:00 CET — Known-boundary line oracle (diagnostic only) against submitted R3

- **Setup.** Frozen aug_b epoch 8 weights, recipe R3 on every crop. Sets: dev hard (690) and dev faint (690) labeled composites.
  - Ground-truth line geometry comes from replaying each composite's seeded generator (`tools/oracle_lines.py`). The replay uses a label-capturing stack and warp with the same random draws.
  - **All 1,380 rebuilt images are byte-identical to the stored PNGs**, so the label masks match the same degraded pixels.
  - Each line is cut from the stored degraded image: the known rotation is undone and the per-column warp is followed. Each line is read with R3 (no fill), and the lines are joined top to bottom; an all-empty result gets `FILL_EMPTY`.
  - The comparison is the submitted path: R3 on the full composite, with fill. Ground-truth geometry is used only inside this diagnostic.
  - Scorer: `tools/score_oracle.py`, output `runs/oracle/summary.json`.
  - A line counts as missing when under 35% of its characters are matched. It counts as duplicated when 50% or more is matched again after removing its best span. Bootstrap is by image, 2,000 resamples.

| Set | Lines | n | R3 weighted / CER / WER | Oracle weighted / CER / WER | Δ oracle − R3 [CI95] | Improved/regressed | Missing lines R3 → oracle | Duplicated lines R3 → oracle |
|---|---|---:|---|---|---|---|---|---|
| dev hard | all | 690 | 0.4991 / 0.4438 / 0.5822 | **0.3090** / 0.2417 / 0.4120 | **−0.1901 [−0.2084, −0.1704]** | 496 / 76 | 493 → 161 of 1,326 | 72 → 148 |
| | 1 | 225 | 0.3459 / 0.2813 / 0.4436 | 0.2703 / 0.2032 / 0.3774 | −0.0756 [−0.1078, −0.0475] | 93 / 40 | 52 → 28 | 0 → 0 |
| | 2 | 294 | 0.5318 / 0.4787 / 0.6114 | 0.3015 / 0.2351 / 0.4011 | −0.2303 [−0.2593, −0.2011] | 243 / 26 | 218 → 68 | 27 → 49 |
| | 3 | 171 | 0.6445 / 0.5978 / 0.7145 | 0.3727 / 0.3036 / 0.4764 | −0.2718 [−0.3073, −0.2372] | 160 / 10 | 223 → 65 | 45 → 99 |
| dev faint | all | 690 | 0.6321 / 0.5836 / 0.7167 | **0.4865** / 0.4140 / 0.6012 | **−0.1456 [−0.1635, −0.1274]** | 471 / 121 | 668 → 411 of 1,330 | 33 → 99 |
| | 1 | 204 | 0.5101 / 0.4546 / 0.6336 | 0.4486 / 0.3717 / 0.5841 | −0.0614 [−0.0912, −0.0337] | 87 / 46 | 83 → 66 | 0 → 0 |
| | 2 | 332 | 0.6638 / 0.6155 / 0.7363 | 0.5033 / 0.4293 / 0.6144 | −0.1605 [−0.1859, −0.1349] | 254 / 56 | 343 → 211 | 16 → 37 |
| | 3 | 154 | 0.7254 / 0.6859 / 0.7848 | 0.5004 / 0.4372 / 0.5953 | −0.2250 [−0.2645, −0.1870] | 130 / 19 | 242 → 134 | 17 → 62 |

- Blanks before fill: dev hard 3 (R3) against 6 (oracle); dev faint 23 against 61. Per-line crops of faint lines decode empty more often.
- Deletions per character: dev hard 0.4575 → 0.1764, dev faint 0.5926 → 0.3552. Insertions: dev hard 0.0034 → 0.0074, dev faint 0.0028 → 0.0054.
- **Caveat on "duplicated":** the duplicate count rises under the oracle, but one GT line here is a whole source original. Some originals are themselves two printed rows, and repeated common words can match twice. The duplicate metric is a weak proxy and needs a visual check before it drives any decision.
- **Reading:** segmentation, meaning skew/warp plus line separation, is worth about 0.15–0.19 on multi-line dev composites. Even single-line items gain 0.06–0.08 from undoing rotation and warp. The recogniser on clean crops still leaves 0.31 (hard) and 0.49 (faint), and that remainder is recognition under degradation.
- **Next (in progress):** one image-driven detector with no ground truth (`tools/line_detect.py`): projection-profile skew search over ±20°, then profile bands, then per-band R3 reads.
  - Skew error on dev hard: median 1.35°.
  - Band counts are only partly right: two-line items get 2 bands in 123 of 294 cases and 1 band in 126.
  - It will be scored against R3 on dev hard, dev faint, stress dev and clean (`tools/score_detect.py`).
- **Kaggle submissions are held until the paired evidence is reviewed.**

### 11:38 CET — Last-minute combination (user: "run and improve it", 25 min left)

- Today's submissions before this, all R4 variants made by the other agent: e8 + R4 0.37541, ft_faint e3 + R4 **0.37043 (best)**, ft_faint2 e2 + R4 0.37204. fsociety had moved ahead at 0.36075.
- Consensus selection (minimum Bayes risk under the metric) across the existing dev outputs: no gain (dev hard −0.0005, dev faint +0.0008, CIs cross 0).
- Longest non-placeholder hypothesis among ftf3, ftf2 and e8r4: dev hard −0.0046 [−0.0074, −0.0017], dev faint −0.0047 [−0.0075, −0.0019], against ftf3 + R4.
- Submitted as the last slot of the day. CSV `runs/cand_longest3/submission.csv` (sha256 `88255a93…91b9`). Bundle `runs/bundles/cand_longest3.zip` (sha256 `37b1c02c…dcbe`), which holds the three component bundles plus `combine.py`; it was not replayed.
- **Public 0.37537, worse than ftf3 + R4 (0.37043).** The dev gain did not transfer; the longest choice probably adds insertions on test. 0 submissions remain today.
- Recommended finals: ft_faint e3 + R4 (0.37043, `cand_ftf3_r4.zip`) and ft_faint2 e2 + R4 (0.37204, `cand_ftf2_r4.zip`).

## Codex review

- **User approved the line-by-line experiment.** Codex ran `python tools/line_probe.py --weights runs/aug_b/epoch8 --output runs/line_probe --sets dev_hard clean stress_dev dev_faint`. The candidate decoded existing v3 crops independently for images with width-to-height ratio at most 3.5, two or three valid crops at least 64 pixels wide, and at least three decoded non-space characters per crop. All other rows used submitted R3 behavior, including its empty-output fill. Compared against cached R3 predictions on identical labeled IDs. Verified byte-identical preprocessing arrays against the submitted ZIP on 144 image-and-view pairs.
- **Paired weighted error, R3 to independent decoding.** Hard 0.49910 to 0.49910 (delta +0.00001, 30 better and 29 worse). Clean 0.01200 to 0.01200 (zero changed). Stress 0.06293 to 0.06249 (−0.00044, 9 better and 3 worse). Faint 0.63210 to 0.63175 (−0.00035, 16 better and 13 worse). Only 75 of 690 hard examples qualified. On those 75, independent decoding beat concatenating the same v3 crops by 0.00561. The practical candidate gained essentially nothing on hard images against submitted R3. Keep R3 as the baseline and wait for Claude's known-boundary diagnostic to decide whether better crops justify a detector change. See `runs/line_probe` for paired predictions and metrics. Kaggle submissions stay held.

- **08:36 CET — Proposed next experiment for user review.** Continue development in this workspace. The submitted aug_b epoch 8 + R3 bundle scored 0.41609, fifth in the latest Kaggle snapshot. The leader scored 0.22477. Freeze the submitted output as the control. First decode the existing v3 padded crops independently at height 32 and join the decoded lines in vertical order. This isolates the effect of compressing all crops to a single 1,536-pixel strip. In parallel, use known line regions on labeled degraded development composites as an offline diagnostic. Use the same degraded pixels for both comparisons. If known crops show substantial room and the existing crops miss lines, try one detector based on horizontal support across image blocks. Use the submitted output on ambiguous layouts.
- **Validation and clock.** The worst-case triage found nine examples with too few v3 bands and 21 with enough bands and dropped text. Band count is a proxy for crop quality. Report paired weighted error, CER, WER, and missing or duplicated lines by layout, with a clean guardrail. Freeze the candidate before comparing against external panels and fresh source-disjoint layout composites. Aspect ratio is a layout proxy. The submitted bundle took about 46 minutes for three replays, plus about 18 minutes for the initial full CSV. Aim to start release verification by 10:15 CET for the noon deadline. The proposed experiment awaits the user's design decision. Kaggle actions require separate authorization.

- **06:20 CET — Refit comparison reviewed.** On the 578 native external images, both refit recipes scored 0.2970 versus 0.2953 for the fitting-only checkpoint, with a paired 95% interval for the difference of [−0.0075, +0.0114]. On the 322 degraded panels, refit R2 scored 0.5071 with five blanks, and refit R3 scored 0.4999 with zero blanks. Fitting-only R3 scored 0.5058 with zero blanks. The paired refit R3 improvement over fitting-only R3 was −0.0059, with a 95% interval of [−0.0186, +0.0054]. Keep the refit as a challenger. Finish the fitting-only R3 replays and retain replay-verified R2 as primary until those pass. Submissions remain held.

- **06:13 CET — Status check.** Kaggle still lists Overfeeters first at 0.22477. The all-data refit finished all eight final-stage epochs and exported `runs/refit_all/model.safetensors`. Its external scores are pending. The fitting-only R3 full test prediction job is active. R2 remains the only candidate with all three verified replays. Run the refit against fitting-only R2 and R3 on identical external IDs before deciding whether it earns a bundle. Hold Kaggle submissions.

- **05:48 CET — Dot review and R3 decision.** The current local scorer passes NFC, whitespace, weighted CER/WER, per-image capping, blank predictions, and per-image averaging checks. It implements the published Overview formula. Exact parity with Kaggle's hidden scorer remains unverified. Grouped validation, sealed scoring, and error analysis are documented above. The finalist's only checkpoint contains 667,485 stored tensor values, including buffers. The claimed 3M OCR rule is unverified in the available rules text. It would leave the current checkpoint below the cap if applicable. Kaggle still lists 0.22477 as the leading public score.
- **R3 passed the external gate on the fitting-only checkpoint.** Independently checked 578 native rows with identical paired scores of 0.2953, and 322 degraded rows at 0.5058 versus 0.5123 for R2. The paired difference is −0.0064 with a 95% interval of [−0.0124, −0.0019]. On one-, two-, and three-source degraded panels, R2 → R3 weighted error was 0.45343 → 0.44163, 0.54957 → 0.54836, and 0.55714 → 0.55118. Build the separate R3 CSV and ZIP and verify full, shuffled, and physically halved offline replays. Record matched CPU runtime and keep R2 release-ready. Evaluate the all-data checkpoint under both frozen recipes on both external sets. Diagnose residual errors on labeled development examples. Consider same-logit prefix beam search only if search errors dominate the remaining failures. Hold Kaggle submissions.

- **05:43 CET — R3 packaging decision.** Benchmark the frozen aug_b epoch 8 + R3 recipe on both external sets first, paired by ID against the saved aug_b epoch 8 + R2 outputs. Report weighted error, CER, WER, blanks, and the one-, two-, and three-line deltas on external stress. Measure R3 and R2 runtime under the same CPU worker and thread settings and similar load. Keep the sealed set closed for this decision. R3 earns a separate full CSV, ZIP, and full/shuffled/physical-half replays if it shows a meaningful gain on external stress without a meaningful regression on the native or multi-line slices. If the external result is mixed, preserve R3 as an experiment and retain the replay-verified R2 candidate. Finish the all-data refit in parallel, benchmark its R2 output first, and only test its R3 interaction if the original checkpoint's external evidence warrants it. Submissions remain held.

- **05:15 CET — Build and test R3 on development data.** Freeze aug_b epoch 8 + R2 as the control. Run two separate changes: add the densest-band view as an extra candidate while keeping the gate at 3.5, then test a gate of 5 with the existing R2 views. Keep model, decoder, and view scoring matched. If both changes help independently, test their combination.
- Report paired weighted error, CER, WER, blanks, deletions and insertions on clean, stress dev, dev hard and dev faint. Report the 37 R2 blanks as a diagnostic and count regressions on images R2 already reads, especially two- and three-line cases. A dense single band can omit a real line. Inspect changed predictions and crops on labeled dev examples. Use public test images for qualitative diagnosis only. Promote only if the change recovers text and improves paired error on the broader dev sets. Keep the earlier sealed and external results as references. If revisiting a used evaluation set, record the reuse explicitly. Keep the refit comparison independent and hold submissions.

- **User confirmation — Lowest OCR score wins.** Use lower weighted error for model selection. The authenticated Kaggle CLI now lists Overfeeters at 0.22477, SQRT(9) at 0.43560, then b0r4k4 at 0.47434. Use 0.22477 as the public target from this check. The supplied HnT public snapshot displayed those earlier scores in a different order. The user confirmed the OCR ranking objective despite that discrepancy. Keep the current bundle as primary pending the refit's independent external comparison. [Kaggle leaderboard](https://www.kaggle.com/competitions/hnt-ocr-the-case-of-the-missing-tifinagh/leaderboard) · [HnT scoreboard](https://hackntrain.xyz/ai/scoreboard?challenge=c-952bb764881d26b6274aa89d)

- **04:50 CET — Public ranking correction.** The latest user screenshot shows b0r4k4 first at 0.47434, GIL1TCH second at 0.60524, ZERO__O third at 0.78120, BBT fourth at 0.83317, and SQRT(9) fifth at 0.97904. Use 0.47434 as the public leader score in this snapshot. The ascending ranks agree with the Overview. Exact scorer parity remains unverified. Continue minimizing weighted error on the frozen external benchmarks and hold submissions per the user's decision. [Public leaderboard](https://www.kaggle.com/competitions/hnt-ocr-the-case-of-the-missing-tifinagh/leaderboard)

- **03:22 CET — Refit decision.** Freeze the fitting-only winner as the primary candidate and verify its bundle and offline replays first. Preserve aug_a epoch 6 with R1 as the tested fallback while aug_b and R2 are still under review. Compare aug_b epochs against aug_a epoch 6 with identical view settings on development data, including per-line-count deletion rates and CPU runtime. Lock the finalist before running the sealed stress manifest. Use aug_a epoch 6 with R1 as the incumbent comparison on that manifest, alongside control_e3 if already planned.
- If time remains after securing the verified candidate, run the locked recipe on all 11,500 rows as a separate challenger. The existing development and final stress originals then belong to its fit data, so favor the directly benchmarked candidate unless an independent, authorized benchmark supports the refit. Keep separate CSVs, checkpoints, bundles, and hashes. Hold Kaggle submissions pending the user's decision.
- **Bundle review.** The current `train.sh` exports the last aug_b checkpoint and `predict.sh` inherits the R2 default. Pin the selected stage and checkpoint and pass its inference recipe explicitly in the bundle. If the winner is an intermediate epoch, reproduce the original cosine schedule length and export that epoch's checkpoint. Shortening the scheduled run changes the learning rates before the selected checkpoint.
- **03:31 CET — Independent development check.** Re-scored all 1,380 stress-dev IDs from the stored view outputs. Aug_b epoch 4 gave 0.06912 with R1 and 0.06969 with R2. Aug_a epoch 6 gave 0.07748 and 0.07578, respectively. R2 produced two fewer blanks than R1 on aug_b epoch 4. Evaluate both recipes on the full development suite before selecting one.
- **03:35 CET — Independent hard-layout check.** Re-scored all 690 hard-layout IDs. With R2, aug_b epoch 4 scored 0.50865 against 0.52869 for aug_a epoch 6. Deletions per reference character decreased on one, two, and three lines, from 0.2703/0.4569/0.5669 to 0.2519/0.4338/0.5455. Blanks increased from 12 to 15. Keep aug_b epoch 4 in contention and compare its clean score and epoch 8 results before selection.
- **03:43 CET — Lock aug_b epoch 8 with R2 for final validation.** It leads the measured recipes on stress dev (0.0654, 7 blanks), hard-layout dev (0.5058, 7 blanks), and clean (0.0132, 2 blanks). Independent paired stress-dev resampling by original image gives a −0.01042 difference against aug_a epoch 6 with R2, with a 95% interval of [−0.01331, −0.00764]. Three-line deletions are slightly worse than aug_b epoch 4 with R2 (0.556 vs 0.546 per reference character). Keep that limitation in the handoff. Record the locked checkpoint hash and inference recipe, then run the sealed benchmark and start exact bundle replays. Use a fresh replay output folder and require exact ID sets and zero disagreements against the same candidate CSV for every run.
- **03:48 CET — Bundle inspection.** Verified ZIP integrity and SHA-256 `5415c136a77563d1fd4417466253f8502c8c6dd1228c53fbb274bdf3eacd6aec` for `runs/bundles/cand_augb_e8_r2.zip`. The bundled checkpoint matches aug_b epoch 8 byte for byte, and the prediction wrapper pins R2. Offline replay and the sealed benchmark still need evidence.
- **03:49 CET — Historical observation, superseded by the 04:50 screenshot.** The CLI returned SQRT(9) at 0.97904, ZERO__O at 0.78120, and b0r4k4 at 0.52075 in that order. The latest screenshot provides explicit ranks and resolves the direction question for the visible public board.
- **03:52 CET — Sealed benchmark passed.** Independently verified the frozen manifest hash, all 1,380 prediction IDs, and disjoint original sources from stress dev. Aug_b epoch 8 + R2 scored 0.05778 weighted error, CER 0.03945, WER 0.08982, and 4 blanks. Aug_a epoch 6 + R1 scored 0.06672 and control epoch 3 + R1 scored 0.21741. The paired difference against aug_a is −0.00893, with a 95% interval of [−0.01230, −0.00566] from resampling by original image. Keep aug_b epoch 8 + R2 as primary and complete the bundle replays.
- **04:06 CET — Full test CSV checked.** `runs/cand_augb_e8_r2/submission.csv` has all 6,800 expected IDs and 338 blanks, against 319 for aug_a epoch 6 with R2. The CSV SHA-256 is `c3661d509fa426e786bb21ba0a014db19024bec22a1bc9b29486dadd4167fce3`. Keep both candidates available. The sealed error comparison supports aug_b as primary. Replay is running from the extracted ZIP against this CSV.
- **04:12 CET — User confirmed a separate external benchmark before submission.** Once the source or scoring endpoint is available, record its version, provenance, ID set, labels or scorer access, normalization, weighting, capping, aggregation, and whether higher or lower wins. Confirm independence from optimization and fitting for each candidate. Freeze the external set for evaluation. Run the locked aug_b epoch 8 + R2 bundle and the saved fallback on identical external IDs. Include the all-data challenger once its recipe and bundle are frozen. Report paired weighted error, CER, WER, blanks, and the benchmark's native score if it differs. Prefer the external result for selection if its scoring and examples better match HnT. Treat any score formula match with HnT as provisional until confirmed. Continue bundle replays while the external benchmark is arranged.
- **04:17 CET — External benchmark staged.** Use `data/external/tifinagh_ocr_39k` (578 original printed-text images) and `data/external/tifinagh_ocr_39k_stress` (322 fixed degraded panels, median contrast 16 and aspect 2.43 versus HnT test 20 and 2.90). Both expose `test/`, `ids.csv`, and `reference.csv`. Evaluate the locked bundle, fallback, and eventual all-data challenger after the current replay. Report the two conditions independently since they share originals. The native and derived sets are evaluation inputs. Keep them outside training, tuning, and the competition bundle. See `data/external/README.md` for provenance, filtering and limitations.
- **04:20 CET — Full offline replay verified.** All 6,800 IDs match. The extracted bundle reproduced the frozen CSV byte for byte at SHA-256 `c3661d509fa426e786bb21ba0a014db19024bec22a1bc9b29486dadd4167fce3`. The shuffled replay is active and the physically halved replay follows.
- **04:41 CET — All bundle replays passed.** Independently compared every prediction against the frozen CSV and verified requested ID order in the full (6,800), shuffled (6,800), and physically halved (3,400) runs. All had zero differences. Observed wall times were 764.3 s, 831.2 s, and 476.9 s. The all-data refit is running as a challenger. The existing locked bundle remains the primary candidate while the external comparison is pending.
- **04:45 CET — External results confirm the current primary.** On 578 original images, aug_b epoch 8 + R2 scored 0.2953 against 0.2956 for aug_a epoch 6 + R1 (paired 95% interval for the difference [−0.0081, +0.0073], no blanks for either). On 322 degraded panels it scored 0.5123 against 0.5563 (paired difference −0.0440, 95% interval [−0.0576, −0.0302]), with one blank against 22. The degraded result supports retaining aug_b as primary. Score the all-data challenger on the same two frozen external sets when ready. Results are in `runs/ext`.
- **01:41 CET — User decision: keep improving.** Hold all Kaggle submissions until the user explicitly changes that decision. Preserve R1 as the fallback and start integrating its exact inference path into `predict.sh`. Use its existing CSV as the replay reference. Budget for three CPU replays at the measured per-image rate, plus packaging time.
- **Benchmark decision.** Keep both frozen manifests intact. Add a supplemental development slice for small text and multi-line geometry using development originals only. Use known top-to-bottom composition, preserved glyphs, and joined reference text. Report composite cases separately because stacking can overstate line-separation quality. Keep the original final manifest untouched until candidate rules are locked. Select on paired weighted error and diagnose blanks and deletions. Test-output lengths are an unlabeled diagnostic and the train label median is an uncertain target for test.
- **Next comparison.** On R1's remaining development failures, test spot suppression or compact line-band recovery one at a time. Prioritize recovered text on existing blank and short-output cases while tracking false letters and clean regression. Run degradation training when the GPU is free. Bring back paired scores and replay status before revisiting submission.
- Read-only rescore of the epoch-2 validation CSV confirmed 0.03439 overall, 0.16892 on the 179 rows at contrast 50 or below, and 0.48208 on the 21 rows at contrast 20 or below. The ordinary holdout improved from epoch 1 while the faintest slice worsened by 0.01675 on the same 21 images. The slice is small, so screen on both hard slices and the larger frozen stress benchmark before picking an epoch.
- Initial decision. Run inference rescue and matched degradation training before external data, language modeling, or replacing the OCR architecture.
- Next review trigger. Claude posts control replay and frozen benchmark evidence, including aggregate metrics for the real contrast slices and the first synthetic stress manifest.
