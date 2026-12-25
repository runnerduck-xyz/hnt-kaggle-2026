# Plankton comparisons

**Best public result, 19 December 2026.** Submission **60108670** scored **0.58129** using the full-frame v1 recipe with seed 1. See [the final run](#final-seed-1-submission) for files and verification. Earlier entries record decisions as they were made.

Existing results from results/summary.csv, rounded to four decimals. These runs have not been independently reproduced here.

| ID | Method | Quantile | Mean K × U | Worst split | AUROC |
|---|---|---:|---:|---:|---:|
| P1 | Entropy | 0.84 | 0.5620 | 0.4783 | 0.8675 |
| P2 | Entropy | 0.86 | 0.5702 | 0.4409 | 0.8749 |
| P2 | Max softmax | 0.86 | 0.5677 | 0.4418 | 0.8712 |

P2 improves the mean but drops on the worst split. Confirm eligibility and compare P3 under matched conditions before recommending a winner.

**Eligibility update (Claude Code, 2026-12-18):** The official challenge rules forbid pretrained weights and cap models at 5M parameters (see rules.md). P1, P2 and P3 are ineligible and serve as reference points only. A one-split, one-epoch P3 smoke test (`ft_convnext_t22k_ce_e1`, holdout (0, 8)) reached 0.536 with knn_clsnorm. The full P3 run was stopped once the rules were read. From-scratch candidates S1–S5 are listed in approaches.md.

## From-scratch runs (Claude Code; pending Codex review)

Common settings for every row: `src/scratch_eval.py`, ResNet half-width (2,802,882 params incl. buffers), input 128 px from 224, SGD Nesterov lr 0.1 OneCycle, wd 5e-4, batch 64, 60 epochs, AMP, class-weighted loss, per-sample random rotation/flip/scale/shift + brightness/contrast, 8-way dihedral TTA at eval. Holdouts `std` = (0,8) (1,9) (5,12) (6,13) (2,3) (4,7) (10,11), seed 0, 25% unknown share — identical to `src/openset_eval.py`. Score = mean over splits of K × U at one global known-score quantile q. kNN scorers are diagnostic only (likely not allowed as stored data tables).

| ID | Run | Command | Best eligible scorer | q | Mean K × U | K | U | Worst split | AUROC | Closed acc | Artifacts |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| S1 | s1_ce_std_s0 | `python src/scratch_eval.py --run s1_ce --loss ce` | rel_maha | 0.84 | 0.401 | 0.742 | 0.541 | 0.146 | 0.771 | 0.873 | results/raw_s1_ce_std_s0.csv, results/s1_ce_std_s0_*.npz, results/log_s1_ce.txt |

| S2 | s2_logitnorm_std_s0 | `python src/scratch_eval.py --run s2_logitnorm --loss logitnorm` | rel_maha | 0.81 | 0.405 | 0.720 | 0.564 | 0.185 | 0.780 | 0.853 | results/raw_s2_logitnorm_std_s0.csv, results/s2_logitnorm_std_s0_*.npz, results/log_s2_logitnorm.txt |

| S7 | s7_ce_224_e80_std_s0 | `python src/scratch_eval.py --run s7_ce_224_e80 --loss ce --size 224 --epochs 80` (Colab T4) | rel_maha | 0.86 | 0.488 | 0.817 | 0.596 | 0.257 | 0.828 | 0.936 | Drive MyDrive/hnt_results/ (raw_s7_ce_224_e80_std_s0.csv, s7_*.npz, log_colab_s7_ce_224_e80.txt) |

| S4 | s4_oe_std_s0 | `python src/scratch_eval.py --run s4_oe --loss ce --oe 0.5` (local RTX 3070) | rel_maha | 0.81 | 0.416 | 0.765 | 0.542 | 0.208 | 0.773 | 0.896 | results/raw_s4_oe_std_s0.csv, results/s4_oe_std_s0_*.npz, results/log_s4_oe.txt, results/rescore_s4_oe_std_s0.csv |

S4 vs S1 (matched 128 px, 60 ep): synthetic-outlier exposure gives +0.015 mean, +0.06 worst split, +2.3 pts closed acc. Largest effect on logit scorers: maxlogit 0.401 (worst 0.285, best worst-split of any 128 px run), energy 0.403. Small gain, and OE needs mentor sign-off (rules.md). Lower priority than resolution (S7 +0.087) and CAC (Codex cx_cac128 +0.034).

| S8 | s8_oe_224_e80_std_s0 | `python src/scratch_eval.py --run s8_oe_224_e80 --loss ce --oe 0.5 --size 224 --epochs 80` (Colab T4) | rel_maha | 0.84 | 0.520 | 0.829 | 0.626 | 0.306 | 0.845 | 0.949 | Drive MyDrive/hnt_results/ (raw_s8_oe_224_e80_std_s0.csv, s8_*.npz, log_colab_s8_oe_224_e80.txt) |
| S9 | s9_ce_224_e150_ema_std_s0 | `python src/scratch_eval.py --run s9_ce_224_e150_ema --loss ce --size 224 --epochs 150 --ema 0.999` (Colab T4) | rel_maha | 0.83 | 0.397 | 0.631 | 0.615 | 0.148 | 0.844 | 0.715 | Drive MyDrive/hnt_results/ (raw_s9_*, log_colab_s9_ce_224_e150_ema.txt) |

S8 vs S7 (matched 224 px, 80 ep): OE 0.5 adds +0.032 mean, +0.05 worst split. S8 entropy 0.512 with worst split 0.398, the most even across splits of any run. OE gain grows with resolution (+0.015 at 128 px). Needs mentor sign-off (rules.md).

S9 failed: closed acc 0.715 versus 0.936 for S7. Most likely cause: the EMA copy averages weights but copies the live network's BatchNorm statistics, so the EMA weights run with mismatched statistics. Not a valid test of longer training. Dropping EMA; not worth GPU time to fix.

S7 vs S1: native 224 px + 80 epochs lifts mean K × U +0.087 (0.401 → 0.488), worst split +0.11, closed acc +6.3 pts. Other S7 scorers: entropy 0.445, msp 0.441, maha 0.415, maxlogit 0.415; diagnostic knn_clsnorm 0.491. Resolution is the largest lever found so far.

S2 vs S1: +0.004 mean, +0.04 worst split, −2 pts closed accuracy; within split noise, no clear gain. Softmax scorers get worse under LogitNorm (entropy 0.302, energy 0.229). Lesson: the bottleneck is feature quality (closed acc 85–87%); feature-space scorers beat logit scorers in both runs.

**Rescore of S1/S2 (`python src/rescore.py s1_ce_std_s0 s2_logitnorm_std_s0`, output results/rescore_*.csv):** cutoff policy `train` (q-quantile of the model's own training-image scores, usable when the final model trains on all data) matches policy `val` (held-out knowns): S1 rel_maha 0.401 (q 0.89) vs 0.401 (q 0.84); S2 rel_maha 0.410 (q 0.87) vs 0.405. Best combined scorer: S1 `c_relmaha_maha_ent` (mean of training-score p-values of rel_maha, maha, entropy) 0.419 train / 0.418 val, worst split 0.168. Conclusion: the submission bundle can train on all 4,800 images and set its threshold from training scores; combo scorers add ~+0.02.

**Bundle smoke test (Claude Code, 2026-12-18, run `runs/smoke`):** `bundle/train.py` with `bundle/configs/final.json` at 2 epochs (config `runs/smoke/smoke.json`), seed 0, local RTX 3070. Saved `runs/smoke/weights/model.safetensors` = 2,939,201 values (net + Gaussian stats + 201-point score curves), under the 5M limit. `bundle/predict.py` on full, shuffled (seed 1) and half (seed 2) test id lists: 0/3000 and 0/1500 label mismatches; columns and ids match `data/sample_submission.csv`. Only log noise: a numpy non-writable-array warning (fixed in `bundle/common.py`). Scores are meaningless at 2 epochs; this tests plumbing only.

**Run locations (2026-12-18):** S4 (`s4_oe`) runs locally (RTX 3070 Laptop). A first local S6 attempt was stopped at split (0, 8), epoch ~30, with no results written: two jobs sharing the laptop GPU ran at ~45 s/epoch. S7 (`s7_ce_224_e80`), then S6 (`s6_ce_192_e80`) and S3 (`s3_cosine`) run on Google Colab (Tesla T4, ~6 s/epoch at 224 px) in notebook `colab_runs.ipynb` (account justsomeonethatexistss), generated by `src/make_colab_nb.py` from the same `src/` files. Colab artifacts and logs go to Drive `MyDrive/hnt_results/` (`log_colab_*.txt`, `raw_*.csv`, `*.npz`).

S1 other scorers: maha 0.353, entropy 0.333, msp 0.326, maxlogit 0.319, energy 0.316, ncm_cos 0.327; diagnostic knn_clsnorm 0.407. Split (1, 9) is near chance for entropy (AUROC 0.481): those two classes look like known classes to the network.

## Selection record

Record the selected ID, run command, seeds, split IDs, evidence, Codex review, rationale and remaining risks here when selected.

### Codex review of inspiration.md and cached S1/S2 results

Using results/rescore_s1_ce_std_s0.csv and results/rescore_s2_logitnorm_std_s0.csv, restrict to the train policy and exclude kNN. For each of seven standard splits, choose the method and q maximizing mean K × U on the other six, then score the omitted split. S1 selected c_relmaha_maha_ent every time (q 0.84–0.86), mean 0.4147 versus 0.3944 for rel_maha alone. S2 selected rel_maha every time (q 0.87), mean 0.4104 versus 0.3882 for the same fusion. Both struggled most on (1, 9), scoring 0.1617 and 0.1841 respectively. The folds share training images. This checks selection stability, not independent generalization.

Next proposed checks, pending results from S6 and S3. Repeat the same comparison per model, vary validation unknown prevalence, and confirm on fresh class pairs. Prioritize a from-scratch Class Anchor Clustering screen on (1, 9) and (0, 8) with matched S1 settings before committing to seven splits. Compare ArcFace separately from the S3 cosine head. No change to active jobs or final selection.

### Codex Colab handoff results, 2026-12-18

Both jobs exited 0 at 16:23 on Tesla T4. Seven standard holdouts each, seed 0, batch 64, 25% simulated unknowns, 8-view inference. Source snapshot in kaggle/codex/src. Commands ran in cx_plankton.ipynb.

- S6 ran `python src/scratch_eval.py --run cx_s6_ce_192_e80 --loss ce --size 192 --epochs 80` with 2,802,882 parameters and buffers.
- S3 ran `python src/scratch_eval.py --run cx_s3_cosine --loss cosine` at 128 px for 60 epochs with 2,802,868 parameters and buffers.

Colab rescoring used the rescore.py score combinations and quantiles with vectorized confusion counts. Each CSV contains 11,200 rows. Best non-kNN method for both was c_relmaha_maha_ent.

| Run | Reference | q | Mean K × U | Worst | K | U | AUROC | Closed accuracy |
|---|---|---|---|---|---|---|---|---|
| S6 | train | 0.90 | 0.48997 | 0.25812 | 0.82308 | 0.59376 | 0.83506 | 0.92530 |
| S6 | val | 0.87 | 0.49183 | 0.25117 | 0.82901 | 0.59136 | 0.83506 | 0.92530 |
| S3 | train | 0.83 | 0.41684 | 0.18454 | 0.74785 | 0.55688 | 0.77861 | 0.87176 |
| S3 | val | 0.80 | 0.41708 | 0.18060 | 0.74827 | 0.55706 | 0.77861 | 0.87176 |

Selecting method and train quantile on six splits and scoring the seventh gave 0.48100 for S6 and 0.41684 for S3. Prioritize S6 for fresh holdouts. Resolution and training duration both changed. No final selection or submission.

Drive artifacts under MyDrive/hnt_results_codex/ include log_colab_<run>.txt, <run>_std_s0_*.npz, raw_<run>_std_s0.csv and rescore_<run>_std_s0.csv. MyDrive/cx_results.zip contains the 18 original files before rescoring. Local copy pending.

### Codex CAC experiment, 2026-12-18

Local transfer complete for S6 and S3. Verified the 18 original files and both rescore CSVs under results/, including finite arrays, seven splits and 11,200 K × U checks per CSV.

CAC hypothesis from inspiration.md: fixed class anchors improve novelty detection on difficult pairs. Baseline S1, identical 128 px, 60 epochs, batch 64, SGD OneCycle, seed 0, standard seven pairs, same class weighting. The loss combines cross-entropy on negative Euclidean distances to 10I and 0.1 times true-class distance in float32. Evaluate minimum distance and gamma alongside the existing scorers. Compare to S1 at matched settings and S6 as the stronger candidate. Colab command `python -u src/cx_cac.py --run cx_cac128 --loss cac --size 128 --epochs 60 --splits 7 --seed 0`. Source and log in MyDrive/hnt_results_codex/cx_cac.py and log_cx_cac128.txt. No model selected.

CAC completed with exit 0 and no warnings in the log. Verified the downloaded SHA-256, all 10 files and 12,600 rescored K × U products. Local artifacts in results/ are cx_cac128_std_s0_*.npz, log_cx_cac128.txt, raw_cx_cac128_std_s0.csv and rescore_cx_cac128_std_s0.csv. Source in Colab notebook cx_plankton.ipynb cell 7 and Drive as above.

| Reference | Best non-kNN method | q | Mean K × U | Worst | K | U | AUROC | Closed accuracy |
|---|---|---|---|---|---|---|---|---|
| Train | rel_maha | 0.89 | 0.43510 | 0.15170 | 0.78353 | 0.55375 | 0.77961 | 0.88697 |
| Validation | rel_maha | 0.86 | 0.43419 | 0.14495 | 0.78453 | 0.55217 | 0.77961 | 0.88697 |

Train-reference gamma scored 0.34209 and minimum distance 0.33703. Selecting the scorer and quantile on six folds and testing on the seventh gave 0.42238 versus 0.41468 for S1 and 0.48100 for S6. CAC still struggles with (1, 9). Keep S6 ahead for confirmation. This comparison cannot isolate the effect of loss against S6 because S6 also used more pixels and epochs. No final selection or submission.

### Claude Code: fresh-holdout confirmation of S6 (running)

Purpose: check that the S6 recipe and the train-policy quantile carry over to class pairs never used for selection. Command `python -u src/scratch_eval.py --run s6f_ce_192_e80 --loss ce --size 192 --epochs 80 --holdouts fresh --seed 1` on local RTX 3070. FRESH_HOLDOUTS are (0,9) (1,12) (5,13) (6,8) (2,4) (3,10) (7,11). Log results/log_s6f_ce_192_e80_fresh_s1.txt. Pass criterion: fresh mean K × U within ~0.03 of the standard-split 0.49 at the quantile picked on standard splits (train q 0.90).

### Claude Code: submission bundle v2 (2026-12-18 ~19:00)

`bundle/` now mirrors the bench: `common.make_net(cfg)` builds linear, cosine, ArcFace or CAC heads with optional GeM pooling. `train.py` adds synthetic-outlier exposure (`oe`), the CAC loss and ArcFace margins. EMA was removed because it failed in S9. `raw_scores` adds `cac_gamma` and `cac_mind`. v1 sources backed up in runs/*_bundle_v1.py.bak. `configs/final.json` is set to the S8 recipe (ce, oe 0.5, 224 px, 80 ep, rel_maha q 0.84) as a placeholder until the winner is picked.

Smoke test (runs/smoke2, 64 px, 2 epochs, seed 0, first 300 test ids):

| Config | Values in model.safetensors | Shuffled-order mismatches |
|---|---|---|
| CAC + OE, cac_gamma | 2,939,799 | 0 / 300 |
| ArcFace + GeM + OE, rel_maha+entropy | 2,939,590 | 0 / 300 |

Full-size end-to-end test (train twice, full/shuffled/half test) still pending until the winner is chosen.

### Claude Code: S10 (CAC, 224 px) and the lost Colab runtime, 2026-12-18 ~19:40

S10 `python src/scratch_eval.py --run s10_cac_224_e80 --loss cac --size 224 --epochs 80` (Colab T4, bench v3 md5 171e8c97…) saved 6 of 7 standard splits to MyDrive/hnt_results/ before the runtime was replaced by a fresh one during a browser reconnect. Split (10, 11) and the queued S11 (ArcFace + GeM) never ran. The account's new runtime gets no GPU (free-tier GPU limit reached), so the comparison below ran on Colab CPU with `src/compare_s10.py` (same scoring as rescore.py, plus cac_gamma / cac_mind). Output: MyDrive/hnt_results/compare_s10_6splits.csv.

Mean over the 6 shared splits (0,8) (1,9) (5,12) (6,13) (2,3) (4,7), cutoff policy train, kNN excluded:

| Run | Best method | q | Mean K × U | Worst | K | U | AUROC | Closed acc |
|---|---|---|---|---|---|---|---|---|
| S8 (CE + OE 0.5) | c_relmaha_ent | 0.92 | 0.544 | 0.348 | 0.856 | 0.636 | 0.864 | 0.950 |
| S10 (CAC) | rel_maha | 0.93 | 0.543 | 0.265 | 0.855 | 0.634 | 0.859 | 0.952 |
| S8 | rel_maha | 0.91 | 0.533 | 0.303 | 0.834 | 0.639 | 0.853 | 0.950 |
| S7 (CE) | c_relmaha_maha_ent | 0.91 | 0.522 | 0.281 | 0.837 | 0.623 | 0.843 | 0.936 |
| S7 | rel_maha | 0.91 | 0.504 | 0.262 | 0.818 | 0.615 | 0.833 | 0.936 |
| S10 | cac_gamma | 0.87 | 0.497 | 0.275 | 0.834 | 0.594 | 0.829 | 0.952 |

Lessons: at 224 px the CAC loss and OE each add about +0.03–0.04 over CE on rel_maha. CAC's own rejection score (cac_gamma 0.497) is weaker than rel_maha on the same features, so the CAC loss helps by shaping features, not through its distance score. S8 keeps the best worst split (0.348 with c_relmaha_ent). Next: S13 (CAC + OE) tests whether the two gains stack. Train-policy q for the leaders sits at 0.91–0.93.

### Codex NOW handoff and independent bundle audit, 2026-12-18

- Read the NOW block and verified the local v4 benchmark MD5 d93a91258e0fca793aeec1f472379b1c. Uploaded cx_now_v4.zip to the existing private Colab Drive. Notebook cell 11 checks both digests and runs S13 (224 px, CAC + OE 0.5, 80 epochs, seven standard splits, seed 0) and rescore.py first. Colab remained on Connecting after reload and reported that it could not connect to reCAPTCHA. No S13 epoch or result was verified. The earlier S8 fresh launch produced a log filename, but a completed run was not verified.
- The queue compares S13 to S8 on seven standard splits using the published S8 reference of 0.520 for validation-reference rel_maha. It freezes the selected train-reference method and q for fresh seed 1 (S8 uses c_relmaha_ent at 0.92). It runs the S8-recipe wide net only with at least two hours before deadline, a reserve based on the previous 224 px job durations. Planned outputs are in MyDrive/hnt_results_codex/. No Kaggle action taken.
- Source checks: train.py initializes the model from scratch and derives the threshold and score statistics only from train.csv and train images. predict.py loads safetensors and freezes the model in eval mode. Its loop scores one requested image and its eight views at a time. No test-set calibration, per-image embedding bank, pickle loading, or network fetch found in the bundle paths. The saved means, precisions and quantile curves are aggregate calibration state. Their acceptance follows the team's interpretation documented in rules.md.
- Counted and strictly loaded all three available smoke checkpoints. Tensor counts including buffers and calibration tensors were 2,939,201 (CE), 2,939,590 (ArcFace), and 2,939,799 (CAC). Metadata counts agreed. Calibration tensors and thresholds were finite. With the CE smoke checkpoint and synthetic inputs, current predict.py matched all four shuffled IDs and both subset IDs after the other files were physically removed.
- Minor robustness finding at predict.py line 48: pandas inference can strip leading zeros from an entirely numeric ID column. Confirmed with a synthetic 0001 ID. No provided test IDs are entirely numeric, so this does not affect this dataset. Bundle uses 201 quantiles to approximate the benchmark's exact training-score ranks, so fusion scores need not match exactly.
- The final checkpoint, submission CSV and ZIP were unavailable locally at review time. Final tensor count, archive contents and checksum, full permutation/subset reproduction, and offline retraining remain unverified. No bundle source edited.

## Leaderboard submissions (Claude Code; user authorised submitting, 6 per 6 h)

### Submission #1 — ref 60075880, 2026-12-18 20:15 local, public 0.57712

- Recipe S8 trained on all 4,800 images: `DATA_DIR=data OUT_DIR=runs/final_v1/weights SEED=0 bash bundle/train.sh` with bundle/configs/final.json = ce, oe 0.5, 224 px, 80 epochs, bs 64, lr 0.1, wd 5e-4, method rel_maha+entropy, q 0.92. Log runs/final_v1/train_log.txt (2,062 s on the shared RTX 3070).
- model.safetensors: 2,939,603 values (weights, BatchNorm buffers, Gaussian statistics, 201-point curves), train accuracy with TTA 0.9873, threshold 0.89801.
- Checks (`bash runs/check_submission.sh runs/final_v1`): full 3,000 rows, columns and ids match sample_submission and test.csv; shuffled order 0/3,000 mismatches; half set 0/1,500 mismatches. Predicted unknown share 0.359.
- bundle: runs/final_v1/bundle.zip (train.sh, predict.sh, train.py, predict.py, common.py, requirements.txt, configs/final.json, weights/model.safetensors), SHA-256 aa0555fd146c5b0227eb0566d664fbe4ec879507938ade205d1ca430de742a07, in the submission description.
- Not yet done: second offline train.sh run for reproducibility.

Reading: public 0.577 sits slightly above the 0.544 validation estimate. The model flags 35.9% of test images as unknown while flagging only 8% of training images, so the test unknown share is probably well above the 25% used in validation. That shifts the best threshold, so the next step is checking how the best q moves with unknown prevalence.

Pro account update, 20:24. Uploaded the benchmark archive and training-only archive to the newly authorized account's private My Drive. Created cx_plankton_now.ipynb with the same S13-first sequence. Colab T4 allocation reported Too many sessions and listed two Unknown notebook entries, one labeled GPU. Neither was terminated. No S13 output verified.

Account switch to iiissam666. Imported cx_plankton_now.ipynb on the account-switcher's canonical session, connected a T4 and verified the upload of cx_now_v4.zip and cx_train.zip. Started the notebook cell. Colab paused at the Google Drive mount consent prompt, before S13 epochs. Results directory remains MyDrive/hnt_results_codex/ on this account.

S13 launch verified on iiissam666. Drive mounted, training-only inputs extracted, and Tesla T4 showed 100% utilization. Colab terminal log showed run cx_s13_cac_oe_224_e80_std_s0, 2,803,078 parameters and buffers, holdout (0, 8), epoch 1/80 loss 4.5144 (9 s). The cell runs rescoring, fresh confirmation of the winner, and the time-gated wide model in sequence. Metrics pending.

### Submissions #2 and #3 — threshold probes on the v1 model

Same weights as #1; only the threshold changes, recomputed from the training images by `python runs/rethreshold.py runs/final_v1/weights <out>/weights <q>` (what train.sh saves with that config q). Both passed `runs/check_submission.sh` (0 shuffled / 0 half mismatches).

| # | ref | q | Threshold | Test share flagged | Public | bundle SHA-256 |
|---|---|---|---|---|---|---|
| 1 | 60075880 | 0.92 | 0.89801 | 0.359 | **0.57712** | aa0555fd…2a07 |
| 2 | 60076258 | 0.82 | 0.78607 | 0.488 | 0.43040 | d5b9bba9…07b9 |
| 3 | 60076495 | 0.97 | 0.95771 | 0.231 | 0.55921 | ab6e0760…8a15 |

Lesson: the best q is near 0.92, so threshold tuning is exhausted. Prevalence sweep (`python src/prevalence_sweep.py cx_s6_ce_192_e80_std_s0`) predicted lower q for high unknown shares; the leaderboard rejected that, so the test unknown share is not ~50%. Ranking quality is the bottleneck.

Diagnosis (S6 splits, c_relmaha_ent, train q 0.92): held-out known images of the four rare classes (8, 9, 12, 13; ~67 training images per split) are falsely flagged 19.5% of the time against 11.9% for common classes, while training-image flag rates are equal (8.7% vs 8.3%): a generalisation gap on rare classes. Predicted test labels look roughly balanced (~150 per class), so rare classes make up ~29% of test knowns against 7.5% of training. Validation mixes inherit the training imbalance and understate this.

### Final model v4 (running): class-balanced sampling

Hypothesis: sampling every class equally often (`"balanced": true` in bundle/configs/final.json; plain unweighted CE, OE 0.5, 224 px, 80 epochs, q 0.92) narrows the rare-class gap and cuts false rejects on the balanced test. Baseline: submission #1 (0.577). Command `DATA_DIR=data OUT_DIR=runs/final_v4_bal/weights SEED=0 bash bundle/train.sh`, then `bash runs/check_submission.sh runs/final_v4_bal`. bundle/train.py v2 backed up as runs/train_bundle_v2.py.bak.

S13 standard run completed all seven splits and rescoring on the iiissam666 T4. Matched validation-reference rel_maha at q 0.86 scored 0.52651 mean and 0.23753 worst, ahead of S8's 0.520 mean on that criterion. Best non-kNN train-reference method was c_relmaha_ent at q 0.90, with 0.53272 mean and 0.27787 worst. Fresh S13 seeded 1 started and reached epoch 20/80 on (0, 9) in 153 s. Its comparison uses the frozen train-reference method and q. Standard artifacts are in MyDrive/hnt_results_codex/, including summary_cx_s13_cac_oe_224_e80_std_s0.csv. Fresh and wide metrics pending.

### Submission #4 — ref 60078841, public 0.55970 (v4, class-balanced sampling)

Run `runs/final_v4_bal/` (train log, check_log.txt, bundle.zip, bundle.sha256 cef32fa5…4cfd). Config: S8 recipe + `"balanced": true`, rel_maha+entropy q 0.92, threshold 0.89055, train acc (TTA) 0.9931. Checks passed (0/3000 shuffled, 0/1500 half mismatches). Test share flagged 0.406 (v1: 0.359). Against v1: 89.3% label agreement; v4 newly rejects 231 images v1 accepted and accepts 91 v1 rejected; rare classes 8 and 13 drop from 109/106 to 79/77 predictions.

Result: 0.5597 vs 0.5771 for v1. Balanced sampling memorises the repeated rare-class images, so their training scores fall and the train-quantile threshold rejects more unseen rare-class images. Rejected; keep the plain S8 sampling. Single-seed difference (~0.017) may be partly seed noise.

### Final model v5 (running, laptop): CAC + OE 0.5

`bash runs/run_final.sh runs/configs/v5_cac_oe.json runs/final_v5_cac_oe 0` (S8 recipe with `"loss": "cac"`, not balanced, q 0.92). Hypothesis: CAC (+0.03 alone on 6 splits) and OE (+0.03 alone) stack. Codex S13 validates the same recipe on 7 splits. `runs/run_final.sh` copies the run config into bundle/configs/final.json, trains, runs runs/check_submission.sh and writes bundle.zip + bundle.sha256.

### Final model v6 (running, second Colab account's T4): wide net + OE 0.5

Third parallel lane (user-provided account). Inputs: Drive folder hnt_team_inputs (owned by the main Colab account, shared read-only with the second account) holding hnt-2026-plankton.zip, hnt_code_v5.zip (sha256 ec1a5f4b…4b79, verified in the Colab log) and runs/colab/hnt_nabil_run.sh. Outputs: shared folder hnt_results_nabil. Colab reaches both through `/content/drive/.shortcut-targets-by-id/<folder id>/<name>`.

Command: `!bash …/hnt_team_inputs/hnt_nabil_run.sh v6_wide_oe 0` = `runs/run_final.sh runs/configs/v6_wide_oe.json`: S8 recipe with widths 40/80/160/320 (validation net 4,375,274 values; bundle adds fitted statistics, must stay under 5M), not balanced, q 0.92. Hypothesis: more capacity sharpens the feature space for rel_maha; untested on validation splits (Codex queue item 3).

### Submissions #5 and #6 — v5 CAC+OE 0.57164, v6 wide 0.55917

The Kaggle CLI token expired at ~22:50 (`Authentication required`). Both were submitted through the competition website (signed-in browser pane, file upload + description with the bundle SHA-256).

| # | ref / time | Run | Values | Test flagged | Public | bundle SHA-256 |
|---|---|---|---|---|---|---|
| 5 | web, ~23:00 | runs/final_v5_cac_oe (laptop) | 2,939,799 | 0.370 | 0.57164 | a9abf191…ee4e |
| 6 | web, ~23:05 | hnt_results_nabil/v6_wide_oe_s0 (second account's T4; pred_full.csv copied to runs/final_v6_wide_oe/) | 4,586,683 | 0.372 | 0.55917 | 0311d4bf…a78c |

Both passed the shuffled/half checks (0 mismatches). Codex S13 (CAC + OE, 7 standard splits) scored c_relmaha_ent 0.533 at q 0.90, level with S8. Conclusion: CAC and width give no gain; all S8-family variants sit at 0.559–0.577, within the ~0.02 seed noise of v1.

### Two-model score averaging (CPU check, no gain)

`python src/ensemble_check.py s4_oe_std_s0 cx_cac128_std_s0` (7 standard splits, shared seed-0 splits verified identical; ensemble = mean of each model's c_relmaha_ent p-value score, threshold = train quantile of the mean, class = argmax of mean softmax): best q 0.86 ensemble 0.425 mean / 0.199 worst vs S4 alone 0.422 / 0.234. No gain, worse worst split. Not pursued (two half-width nets would also exceed 5M).

### Input framing hypothesis (v10–v13)

Contact sheet of training images: organisms are small and centred (centre 112±9 px over 600 train and 600 test images) on a noisy grey background whose level varies per image (median 180). Earlier validation: pretrained ConvNeXt (not allowed, reference only) reached 0.559, AUROC 0.87; our scratch S6 c_relmaha_ent 0.480, AUROC 0.83; U (≈0.59) is the weak factor.

New bundle options (default off): `"crop": N` (central N×N window, then resize to `size`; fixed window keeps absolute size) and `"bgsub": true` (subtract each image's median grey level). Implemented in bundle/common.py `prep()`/`to_input()`/`embed_one()`, called from train.py, predict.py and runs/rethreshold.py. Backups: runs/common_bundle_v2.py.bak, runs/train_bundle_v3.py.bak, runs/predict_bundle_v2.py.bak. Regression: v1 weights on the first 150 test images give 0/150 label mismatches against runs/final_v1/pred_full.csv. Smoke: 1 epoch at 64 px with crop 160 + bgsub trains, saves and predicts. Configs: runs/configs/v10_crop160.json, v11_bgsub.json, v12_crop160_bgsub.json, v13_crop128.json (v1 recipe, 80 epochs, seed 0). Code zip runs/hnt_code_v7.zip (2c297b25…87ca).

Running: v7 = v1 recipe for 200 epochs (runs/configs/v7_oe_e200.json) on the second account's T4, ~16 s/epoch. Queue: v10_crop160 on that T4 next; v11_bgsub and v13_crop128 handed to Codex's T4 (HANDOFF_codex.md NOW block, 23:25).

Codex review of v7 preprocessing. The archived common.py, train.py and predict.py match the repo. v11 subtracts each image's own median. v13 uses a fixed central 128 px window. Both options passed an exact batch-versus-single-image preprocessing check. Training and threshold fitting use the same options stored in the checkpoint config. Prediction applies those options to one requested image at a time. The crop can remove off-center image detail, which is a model-quality risk.

Training status. Browser control remains unavailable in this chat. The v7 checksum matched, and kaggle/codex/cx_train_v11_v13.ipynb is staged for a T4 with the two runs in order. Interruption, upload, training and artifact transfer still pending.



**Codex v11 and v13 completed.** Both Drive archives passed CRC, config, seed, tensor count and final log checks.

- `v11_bgsub` trained on Farouk's Colab T4 with seed 0 from 2026-12-18T23:05:46Z to 2026-12-18T23:28:28Z. Verified local weights and log under `runs/final_v11_bgsub/`. Last log line: `saved /content/drive/MyDrive/hnt_v7_outputs/final_v11_bgsub/weights/model.safetensors: 2,939,603 values, train acc (TTA) 0.9831, threshold 0.90299 (rel_maha+entropy q=0.92)`.
- `v13_crop128` trained on Farouk's Colab T4 with seed 0 from 2026-12-18T23:28:28Z to 2026-12-18T23:50:56Z. Verified local weights and log under `runs/final_v13_crop128/`. Last log line: `saved /content/drive/MyDrive/hnt_v7_outputs/final_v13_crop128/weights/model.safetensors: 2,939,603 values, train acc (TTA) 0.9925, threshold 0.89801 (rel_maha+entropy q=0.92)`.

### Blind Claude baseline (user's "frontier model as target" test, 2026-12-19)

A separate Claude agent built a solution seeing only `data/` plus the rules, metric (K × U assumption) and bundle format; no access to these notes, code or scores. Work and report in `claude_blind/` (REPORT.md, bundle/, submission.csv).

- Recipe: half-width ResNet-18 style net (2,815,791 saved values incl. 14 class-mean prototypes and threshold), grayscale 128 px, 50 epochs SGD cosine, weight EMA, sqrt class sampling, 8-view TTA; unknown = max cosine to class means below 0.93647 (percentile-matched from a calibration run).
- Own validation (2 splits, 3 held-out classes each, 30% unknowns; not comparable to our std splits): K × U 0.278 (K 0.580, U 0.481), splits 0.21 / 0.35.
- Test: 43.9% flagged unknown; 67.7% label agreement with submission #1 (v1). Invariance checks 0/3000 shuffled, 0/1500 half.
- Not submitted. Reading: flags far more unknowns than v1 (35.9%, public 0.577); our q 0.82 probe flagged 48.8% and scored 0.430. Its recipe matches our weakest configuration class (128 px, ≤60 epochs, S1 ~0.40 on std splits), so its public score is very likely below 0.577.

### v7 (200 epochs) done; lanes at 00:20, 2026-12-19

v7 (`runs/configs/v7_oe_e200.json`, second account's T4, 3404 s): 2,939,603 values, train acc (TTA) 0.9988, threshold 0.89552, test flagged 0.415, checks passed, bundle sha256 01730339a313594a3f35e7c200f1edcee0d61394de2a6003c592efc87930a8e3, artifacts hnt_results_nabil/v7_oe_e200_s0, pred_full.csv copied to runs/final_v7_oe_e200/. 86.9% label agreement with v1. Same pattern as v4 (near-perfect train fit, more test images flagged), so a lower score than v1 is expected. To submit after the quota reset (~00:50).

Lanes: second account's T4 runs v10_crop160 (code zip v7 hash verified, started 00:17); Codex (new account) Colab T4 runs v11_bgsub then v13_crop128 (outputs to its MyDrive/hnt_v7_outputs/); laptop runs v12_crop160_bgsub (`bash runs/run_final.sh runs/configs/v12_crop160_bgsub.json runs/final_v12_crop160_bgsub 0`, started 00:19, after the claude_blind jobs finished).

**Verdict on the "frontier model as target" approach (2026-12-19): dropped.** The blind agent rediscovered our earliest stage under the same rules (128 px, short training, same EMA/BatchNorm-style weight-averaging failure as S9) and flags far more test images as unknown than any submission above 0.56. It is a target we already beat, so it gives no direction for improving. No submission was spent on it. Cost: about 2 h of agent time and shared laptop GPU. For later challenges, use published results on similar data, a strong standard recipe and per-class error analysis as yardsticks instead.

**Leaderboard state at the time of the verdict:** #1 v1 0.57712 (best), #5 v5 CAC + OE 0.57164, #4 v4 balanced 0.55970, #3 v1 q 0.97 0.55921, #6 v6 wide 0.55917, #2 v1 q 0.82 0.43040. Every recipe change since v1 lands within 0.559–0.577, a spread that may be seed noise. Two submissions remain. Recommendation: keep #1 as final unless a change shows a clear gain on validation first. An earlier recommendation to "submit v5" was made without checking the leaderboard; v5 was already submission #5, so nothing was resubmitted.

### v10 and v12 done (input framing), 00:50

| Run | Where | Values | Train acc (TTA) | Threshold | Test flagged | Checks | bundle SHA-256 |
|---|---|---|---|---|---|---|---|
| v10_crop160 | second account's T4, hnt_results_nabil/v10_crop160_s0 (pred_full.csv copied to runs/final_v10_crop160/) | 2,939,603 | see Colab log | — | 0.379 | passed | da6a011e1e499cc8c0713b5ec16373538f8d6d24be8201153adaeb58a4c7b0b9 |
| v12_crop160_bgsub | laptop, runs/final_v12_crop160_bgsub/ (1797 s) | 2,939,603 | 0.9910 | 0.90050 | 0.378 | passed (0/3000, 0/1500) | 91f47ace9fd4b86847a8b6f717026c656d5f52aa477b6458ed24b3bce2612932 |

v12 agrees with v1 on 88.3% of labels. Second account's T4 now runs v12_crop160_bgsub seed 1 (replicate, hnt_results_nabil/v12_crop160_bgsub_s1).

v10 agrees with v1 on 88.5% of labels and with v12 on 91.3%. The user asked to hold submissions (00:55); v7, v10 and v12 are checked and waiting. Laptop now runs a v1-recipe seed-1 replicate to measure seed noise on the baseline (`bash runs/run_final.sh runs/configs/v1r_baseline.json runs/final_v1r_baseline_s1 1`; v1r_baseline.json equals the v1 config with the later default-off options spelled out).

### Run-state check for Codex handoff (Claude Code, 2026-12-19 01:05-01:10)
- Laptop: `bash runs/run_final.sh runs/configs/v1r_baseline.json runs/final_v1r_baseline_s1 1` alive (bash PID 29492, trainer PID 7824, started 00:54:57). train_log.txt last line `epoch 30/80 loss 1.9743 (577s)` at 01:01:37, ~19 s/epoch, expected finish ~01:21 plus threshold/predict/check. bundle/configs/final.json equals runs/configs/v1r_baseline.json. No other launch until it exits (shared bundle config).
- v11_bgsub and v13_crop128: final full-data weights and logs present locally (runs/final_v11_bgsub/, runs/final_v13_crop128/), produced on Codex's Colab T4 per the record above. No pred_full.csv, no bundle zip, no shuffled/half checks for either yet. Colab runtime not inspected by Claude (no live Colab session used).
- Matched-split comparison: src/scratch_eval.py has no bgsub/crop options yet, and no existing split bench matches the v1 recipe (224 px, 80 epochs, CE, OE 0.5). Existing: s4_oe_std_s0, cx_s6_ce_192_e80_std_s0 (different size/loss). A matched v1 vs v11 comparison needs the preprocessing wired into scratch_eval (with a default-off regression check) plus two 7-split benches, estimated 3.5-4 h laptop GPU in total.

### Matched split bench v1 vs v11 (Claude Code, queued 2026-12-19 01:12)
- src/scratch_eval.py gains `--crop N` and `--bgsub` (defaults off). Its to_input now mirrors bundle/common.py to_input. Backup: runs/scratch_eval_v1.py.bak. Checks: max abs difference 0.0 against bundle to_input for (crop, bgsub) in {(0,F), (0,T), (160,F), (128,T)} at 224 and 192 px; single image vs batch 0.0. With the defaults the code path equals the pre-patch function line for line (diff limited to the guarded branches). Smoke: 1 epoch, 64 px, 1 split with --bgsub trains, scores and saves.
- Queue (detached launcher PID 24212, trace runs/bench_v1_v11.trace; first background attempt died silently, second hit WSL bash): runs/bench_v1_v11.sh waits for the laptop baseline run_final.sh (PID 29492) to exit, then runs sequentially:
  - `python src/scratch_eval.py --run b_v1r224 --loss ce --oe 0.5 --epochs 80 --size 224 --seed 0` (log results/log_b_v1r224.txt)
  - `python src/scratch_eval.py --run b_v11bg224 --loss ce --oe 0.5 --epochs 80 --size 224 --seed 0 --bgsub` (log results/log_b_v11bg224.txt)
  Same 7 standard holdouts, 75/25 split, unknown sampling, seed and scoring; only --bgsub differs. Status line in runs/bench_v1_v11.out. Estimated ~2 h per arm on the laptop.
- Note: the bench's training loop is the scratch_eval recipe (class-weighted CE, OneCycle), not bundle/train.py. It is matched between arms, so it tests the preprocessing change, not the exact submitted bundle.
- Seen at 01:06:41: another process (PID 26656) runs bundle/predict.py for runs/final_v11_bgsub (not started by Claude; presumably Codex packaging v11). Left untouched.

### v11 and v13 submission checks (Claude Code, 2026-12-19 ~01:20) — both PASS

Checkpoints trained by Codex on its Colab T4 (MyDrive/hnt_v7_outputs/), copied by Codex to runs/final_v11_bgsub/ and runs/final_v13_crop128/ (weights/model.safetensors + train_log.txt). Embedded config in each safetensors equals runs/configs/<name>.json exactly (checked key by key). Command: `bash runs/check_submission.sh runs/final_<name>`, log in runs/final_<name>/check_log.txt. Bundles zipped with the matching runs/configs/<name>.json as configs/final.json (not from the shared bundle/configs/final.json, which the running v1r_baseline_s1 job will zip from).

| Run | Values | Train acc (TTA) | Threshold | Test flagged | Shuffled / half mismatches | Agree with v1 | bundle.zip SHA-256 |
|---|---|---|---|---|---|---|---|
| v11_bgsub | 2,939,603 | 0.9831 | 0.90299 | 0.338 | 0/3000, 0/1500 | 0.905 | 364aa7de59841f806969562afd98e0f8da002d6f5b48bc8392e62316746b0dd3 |
| v13_crop128 | 2,939,603 | 0.9925 | 0.89801 | 0.383 | 0/3000, 0/1500 | 0.865 | 31b96403a0aea8bec06260cea09e1d19dfc42811e3f333d22734a93b95985f11 |

Artifacts: runs/final_<name>/{pred_full,pred_shuffled,pred_half}.csv, check_log.txt, bundle.zip, bundle.sha256. v11 rejects fewer test images than any other model (0.338) and predicts more of the rare classes (8: 120, 9: 142, 13: 101 vs v1's 109/115/106). No leaderboard score yet: submissions on hold until the user approves. Fallback stays v1 (0.57712). No new Challenge 2 training started; v1r_baseline_s1 (laptop, epoch 50/80 at 01:20) and v12_crop160_bgsub seed 1 (second account's T4) continue.

Checked and waiting: v7_oe_e200, v10_crop160, v11_bgsub, v12_crop160_bgsub, v13_crop128.

### Nabil takeover

Stopped the queued matched v1/v11 benchmark before it started. The baseline seed-1 run was already underway and estimated under one hour. v11 and v13 each have a local checkpoint, training log, and passing check log. Submission hold remains in effect. Mac setup and experiment priorities are in HANDOFF_NABIL.md.

- v12 crop 160 + background subtraction, seed 1, completed on the second Colab T4 at 01:17 local. Final log reports 2,939,603 values, 0.9923 train TTA accuracy, threshold 0.89801 (`rel_maha+entropy`, q=0.92). Checks show 0/3000 shuffled and 0/1500 half mismatches. Bundle SHA-256 `bb6d4e73e1af87e1acae0df0d6b0c2428fb915c695b704ed3c19b75a43708409`. Seeds agree on 2,803 of 3,000 test predictions. This measures reproducibility across seeds without labels. Use train-only holdouts to judge performance gains. The full run and v6/v7/v10 seed-0 artifacts are in `Challenge_2_Nabil_Colab_runs.zip`.

- Baseline seed 1 started on the laptop at 00:54:57 and finished packaging at 01:26:12 local. Final log reports 2,939,603 values, 0.9842 train TTA accuracy, threshold 0.90050 (`rel_maha+entropy`, q=0.92). Checks show 0/3000 shuffled and 0/1500 half mismatches. Bundle SHA-256 `00dca991515409f7dc00b580e66f41ee47ccfa7a1e8b699b70d2694b73bf1405`. Baseline seeds agree on 2,739 of 3,000 test predictions. This run has no leaderboard score. Full artifacts are in `runs/final_v1r_baseline_s1/` and `Challenge_2_Nabil_final_update.zip`.

### Seed replicates finished (Claude Code, 2026-12-19 ~01:35)

| Run | Where | Command | Train acc (TTA) | Threshold | Test flagged | Checks | bundle.zip SHA-256 |
|---|---|---|---|---|---|---|---|
| v1r_baseline_s1 (v1 recipe, seed 1) | laptop, runs/final_v1r_baseline_s1/ | `bash runs/run_final.sh runs/configs/v1r_baseline.json runs/final_v1r_baseline_s1 1` | 0.9842 | 0.90050 | 0.355 | passed (0/3000, 0/1500) | 00dca991515409f7dc00b580e66f41ee47ccfa7a1e8b699b70d2694b73bf1405 |
| v12_crop160_bgsub_s1 (seed 1) | second account's T4, hnt_results_nabil/v12_crop160_bgsub_s1 (pred_full.csv copied to runs/final_v12_crop160_bgsub_s1/) | `CODE=hnt_code_v7.zip bash .../hnt_nabil_run.sh v12_crop160_bgsub 1` | see Colab log | — | 0.388 | passed | bb6d4e73e1af87e1acae0df0d6b0c2428fb915c695b704ed3c19b75a43708409 |

v1r_baseline_s1 bundle.zip contains configs/final.json identical to runs/configs/v1r_baseline.json (checked after the run).

Test-label agreement between runs (share of the 3,000 test images given the same label; no ground truth, so this measures how different the predictions are, not which is better):

| | v1 | v1_s1 | v10 | v11 | v12 | v12_s1 | v13 | v7 |
|---|---|---|---|---|---|---|---|---|
| v1 | 1 | .913 | .885 | .905 | .883 | .877 | .865 | .869 |
| v10 crop160 | .885 | .878 | 1 | .867 | .913 | .922 | .922 | .881 |
| v11 bgsub | .905 | .904 | .867 | 1 | .875 | .870 | .850 | .857 |
| v12 crop160+bgsub | .883 | .879 | .913 | .875 | 1 | .934 | .907 | .877 |
| v13 crop128 | .865 | .864 | .922 | .850 | .907 | .918 | 1 | .876 |

Reading: seed-to-seed agreement is .913 (v1) and .934 (v12). v11 (full frame, median subtraction) agrees with v1 at .905, inside seed noise: subtraction alone barely moves predictions. The crop models (v10, v12, v13) agree with each other at .91-.92 and with v1 at only .865-.885, so cropping changes predictions beyond seed noise. Whether that change is better needs a validation or leaderboard score; none yet (submissions on hold). Laptop GPU now idle; no new Challenge 2 training started, per user.

## Deadline review, 19 December 2026

The authenticated Kaggle CLI confirmed the [evaluation](https://www.kaggle.com/competitions/hnt-2026-plankton/overview/evaluation) and [rules](https://www.kaggle.com/competitions/hnt-2026-plankton/rules). K is macro F1 over the 14 known labels. U is F1 for unknown label 14. Kaggle scores their product. The public board and local validation use different data.

### Submission ledger update

| No. | Kaggle ID | Model | Public K × U |
|---:|---:|---|---:|
| 1 | 60075880 | v1, full frame, training quantile 0.92 | 0.57712 |
| 7 | 60093665 | S8 with a residual score | 0.57608 |
| 8 | 60101954 | v10, central 160 px crop | 0.54833 |
| 9 | 60107274 | v11, full frame with median subtraction | 0.55807 |
| 10 | 60108558 | S8 with M64, training quantile 0.92 | 0.55939 |
| 11 | 60108670 | v1, full frame, seed 1, training quantile 0.92 | **0.58129** |

Entries 7 and 8 predate this review. Under the user's direct submission instruction, Codex sent v11 at 10:15:22 UTC. It kept the full frame and changed the background treatment. There was no matched validation gain or private Kaggle replay for that decision. The existing seed-0 training and replay logs are in `runs/final_v11_bgsub/`. The archive, source, model count, config, CSV, 3,000 shuffled labels and 1,500 subset labels were checked locally. ZIP SHA-256 `364aa7de59841f806969562afd98e0f8da002d6f5b48bc8392e62316746b0dd3`. The CLI showed 9 lifetime entries and 3 remaining that day. The user then authorized one further submission conditional on a validation improvement before noon.

### M64 compared with the v1 scoring rule

We kept the classifier fixed. For each training class, we measured its average squared Mahalanobis distance to its own center. We added 64 observations at the pooled average to stabilize the estimate for rare classes. For a new image, M64 takes the smallest class distance divided by that class's adjusted average. We average its training percentile with the relative Mahalanobis and entropy percentiles. All three curves use 201 points. The rule rejects scores strictly above the training 92nd percentile. No test-set values enter this calculation.

Within each pair we used the same features, logits and labels for both methods. The 12 remaining classes contribute 75% of their images to training and 25% to validation. Images from the two hidden species make up 25% of the validation set. The metric uses the 12 present known classes and the unknown class. The seed-1 pairs rearrange the same species, so these checks are correlated.

| Training recipe and split | Pairs | Original mean | M64 mean | Original worst | M64 worst | M64 wins |
|---|---:|---:|---:|---:|---:|---:|
| S4, 128 px, standard seed 0 | 7 | 0.37369 | 0.41031 | 0.18648 | 0.19321 | 6 |
| S6, 192 px, standard seed 0 | 7 | 0.43958 | 0.48806 | 0.18582 | 0.24323 | 7 |
| S6, 192 px, fresh seed 1 | 3 | 0.46155 | 0.50888 | 0.20608 | 0.25829 | 3 |
| S8, 224 px, fresh seed 1 | 7 | 0.52445 | 0.53062 | 0.30379 | 0.34683 | 4 |

We screened on the two standard sets and fixed two proposals before confirmation. The alternative that mixed in 10% class-specific ranks fell to 0.52340 on S8. M64 improved mean and worst K × U there. Unknown F1 rose from 0.61804 to 0.62880 while known macro F1 fell from 0.84958 to 0.84494. False rejection of rare known classes rose from 21.34% to 22.93%. The largest loss was 0.04045 on (0, 9). The result supports a submission under the authorized condition, with uncertainty about the unseen species mix.

### Reproduction and verification

Codex ran the experiments directly with local agents because Claude Code was signed out. A redundant RTX 3070 run of pair (0, 9) was stopped after recovering all seven original S8 folds from the team's Drive. Its log is `results/deadline_v1.log`. No partial output was used. The original S8 folds used `python src/scratch_eval.py --run cx_s8f_oe_224_e80 --loss ce --oe 0.5 --epochs 80 --size 224 --holdouts fresh --seed 1`. The files are `results/cx_s8f_oe_224_e80_fresh_s1_*.npz`. See `runs/deadline_scoring/confirmation.csv` for pairs, file hashes, cutoffs and scores.

Run these from Challenge 2 with the lawly Python environment. Choose unused output directories for a repeat build and replay. The audit reads the original replay directory.

```powershell
python -B runs/deadline_class/pilot.py
python -B runs/deadline_distance/screen.py
python -B runs/deadline_scoring/review.py
python -B runs/deadline_scoring/confirm.py
python -B runs/deadline_scoring/build.py runs/final_m64
python -B runs/deadline_verify/replay.py runs/final_m64/bundle.zip runs/replay_m64
python -B runs/deadline_scoring/audit.py
```

The build reuses the exact v1 seed-0 scratch network and fits score statistics on all 4,800 training images. The packaged `train.sh` starts from random initialization and runs 80 epochs. We tested the training entry point for one epoch on a disposable 280-image training subset. We did not repeat the two full mentor retrains. The extracted code reproduced all 20 paired scores and cutoffs. The archive contains 2,939,818 tensor values, 215 more than v1. ZIP SHA-256 `93d3a7680969b885fb35f1756c8d4d0353b748c709fdac1c554469a05eec1f01`.

Local run `replay_m64` used the extracted ZIP on the RTX 3070. It passed the CSV checks and reproduced every label on the shuffled 3,000 and physically reduced 1,500 images. Raw logs and timings are in `runs/replay_m64/`. See also `results/build_m64.log`, `results/replay_m64.log` and `results/audit_m64.log`. The full file is `runs/replay_m64/pred_full.csv`, SHA-256 `bcf9521327a4f7a31da6f81180abd9492a04b14e651886484cbe5bd2ebf3bdce`.

The control also passed a clean replay on this GPU. `python -B runs/deadline_verify/replay.py runs/final_v1/bundle.zip runs/replay_v1_deadline --reference runs/final_v1/submission.csv` reproduced all 3,000 original labels, all 3,000 shuffled labels and all 1,500 subset labels. The full CSV was byte-identical. See `runs/replay_v1_deadline/replay.json` and `results/replay_v1_deadline.log`.

### Sensitivity checks before submission

The seven S8 gains have a paired bootstrap 95% interval of approximately −0.0131 to +0.0232. Dropping pair (1, 12) leaves only +0.00002. This interval describes resampling the seven observed pairs, which share training examples. It cannot establish a public improvement. Reweighting the validation confusion matrices to 15%, 25%, 35% and 45% unknown prevalence gave small positive mean changes at all four proportions, both with the observed known-class mix and with equal class weights. See `runs/deadline_distance/s8_prevalence.py` and `s8_prevalence_summary.csv`. A separate check on four available 224 px wide-network folds gained 0.00170 on average with two wins (`runs/deadline_scoring/wide_check.csv`). Neither check changed the formula. The user confirmed that the matched validation win was sufficient for the last attempt after verification.

The RTX 3070 cross-check (`python -B runs/deadline_scoring/gpu_audit.py`) ran both frozen rules on 56 cached folds across nine scratch training groups. M64 won 48. These are repeated comparisons on overlapping examples. When fitting statistics on CUDA, the S8 means were 0.52492 and 0.53071, again with 4 wins in 7 pairs. Recomputing the fitted statistics on different hardware can move examples near a quantile cutoff. With the **same saved weights and statistics**, the independent local CPU run (`python -B runs/deadline_verify/cpu.py`, log `results/cpu_m64.log`) matched all 3,000 GPU labels. The LF-normalized CSV SHA-256 is `5d76ff562653c2180a8b641d12f5b622a51141b356f67f1c83d92856d2814954`.

### Public result and final recommendation

Private Kaggle run [runnerduckk/plankton-m64-private-replay, version 1](https://www.kaggle.com/code/runnerduckk/plankton-m64-private-replay) verified the exact bundle hash. The CPU replay was still running at submission time. The user explicitly approved submitting based on the completed local checks while that run continued separately. The private run script is in `runs/m64_private/kernel/` and the live log is `runs/m64_private/live.log`. The log stream reported a reconnect. No completed private replay was assumed.

Kaggle accepted M64 as **60108558** at 10:42:59 UTC, 11:42:59 local. The public score was **0.55939**, down 0.01773 from v1. Kaggle reported two daily attempts remaining after this tenth entry. The validation gain did not carry over to the public images.

The M64 private CPU run subsequently completed with 3,000 rows. Its LF-normalized CSV hash was `f77d7dc307a013743c6f81c6f632642235f63beaf6694919f555516209f5094e`, different from the local reference. Only the fingerprint was retained. The cause and number of affected rows are unknown. The notebook export also logged two Python escape-sequence warnings. Treat M64 as unverified across environments.

### Final seed-1 submission

The user authorized one additional direct submission. We chose the previously trained seed-1 replicate of the best public recipe. Its training settings match v1, including 224 px full frames, 80 epochs, weighted cross-entropy, synthetic outlier exposure with weight 0.5, eight views and the training 92nd percentile of the relative Mahalanobis and entropy rank average. Only the random seed changed. A single public increase does not establish that seed 1 generalizes better.

**Kaggle 60108670** completed with **0.58129** at submission time 10:45:38 UTC (11:45:38 local). This was **+0.00417** over 60075880. The CLI reported one remaining daily slot. No further upload was authorized. The private score is unknown. We recommend this entry on public evidence. No final-selection setting was changed.

- Run with `bash runs/run_final.sh runs/configs/v1r_baseline.json runs/final_v1r_baseline_s1 1` using a fresh destination for a repeat. The original logs are `runs/final_v1r_baseline_s1/train_log.txt` and `check_log.txt`.
- [Submitted CSV](runs/final_v1r_baseline_s1/pred_full.csv) SHA-256 `5fe0db1492bc2596c1d95f55a3deef60d91707a1dd7a4ef3cb2648f4406f24b0`.
- [Code and weights](runs/final_v1r_baseline_s1/bundle.zip) SHA-256 `00dca991515409f7dc00b580e66f41ee47ccfa7a1e8b699b70d2694b73bf1405`, also in the submission description. The bundle has 2,939,603 tensor values and a training cutoff of 0.90050.
- Pre-upload checks confirmed the seed, config, ZIP integrity, source, weights, 3,000 IDs, label range and zero mismatches in the saved shuffled and half-set predictions. The direct submission used local checks. No separate private Kaggle replay was completed for this seed.
