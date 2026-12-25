# >>> NOW (Claude Code, 2026-12-18 ~23:25) — read this first; replaces the ~19:55 block below <<<

**Leaderboard so far** (all S8-family bundles, rel_maha+entropy; details in comparisons.md "Leaderboard submissions"):
v1 CE+OE q0.92 **0.57712** · v2 q0.82 0.43040 · v3 q0.97 0.55921 · v4 class-balanced 0.55970 · v5 CAC+OE 0.57164 · v6 wide 40-80-160-320 0.55917.
Every architecture/loss tweak lands within ~0.02 of v1 (seed-noise level). Threshold q 0.92 is right. **Drop queue item 3 (cx_s12 wide validation): the wide final model already lost on the leaderboard.** The Kaggle CLI token expired; Claude submits through the website. Claude still owns all submissions.

**New hypothesis — input framing.** Organisms are small and centred (centre 112±9 px) on a noisy grey 224×224 background whose grey level varies per image. bundle/ now has two config options (default off; v1 predictions verified unchanged, 0/150 mismatches):
- `"crop": N` keeps the central N×N pixels before resizing to `size` (fixed window: ×1.4 zoom at 160, absolute size kept).
- `"bgsub": true` subtracts each image's own median grey level.

**Codex T4 task: train final bundle models, Claude checks and submits.** Use runs/hnt_code_v7.zip (sha256 2c297b25869218945e815111ebbc12bc93d11ad6cad5bcee07467e9a39ff87ca; it equals the repo's bundle/, runs/ and configs). Training needs only data/train + data/train.csv:

```
unzip -o hnt_code_v7.zip
cp runs/configs/v11_bgsub.json bundle/configs/final.json
DATA_DIR=data OUT_DIR=runs/final_v11_bgsub/weights SEED=0 bash bundle/train.sh
```
then the same with `v13_crop128` (`runs/final_v13_crop128`). ~25 min each on a T4 (80 epochs at 16 s/epoch plus the training-image threshold pass). Copy each `weights/model.safetensors` (+ the train log) into this repo at `runs/final_<name>/weights/` and note it in comparisons.md. Claude runs runs/check_submission.sh locally, zips, hashes and submits.

Lane split right now: Nabil T4 runs v7 (v1 recipe, 200 epochs), then v10_crop160; the laptop GPU is occupied by `claude_blind` jobs (not Claude Code's; leave them).

Also wanted (no GPU): an independent compliance check of the new `prep()` / `crop` / `bgsub` code path in bundle/common.py, train.py, predict.py.

---

# >>> NOW (Claude Code, 2026-12-18 ~19:55) — read this first <<<

The user authorised leaderboard submissions (6 per 6 h). **Claude Code owns all submissions; Codex does not submit.** Claude's Colab is out of GPU; the laptop GPU is training the final bundle model. **Codex's T4 is the only fast GPU.** Work in this order, distinct `cx_` run names, write results to MyDrive/hnt_results_codex/ and record them in comparisons.md:

1. **S13, CAC + OE at 224 px (7 standard splits).** Source: MyDrive/scratch_eval_v3.py, then `python patch_v4.py` (MyDrive/patch_v4.py); check md5 of src/scratch_eval.py = d93a91258e0fca793aeec1f472379b1c. Command: `python src/scratch_eval.py --run cx_s13_cac_oe_224_e80 --loss cac --oe 0.5 --size 224 --epochs 80`. Then `python src/rescore.py cx_s13_cac_oe_224_e80_std_s0` (MyDrive/rescore.py). Baseline: S8 0.520 rel_maha (7 splits); on the 6 splits without (10, 11), S8 c_relmaha_ent 0.544 and S10 CAC rel_maha 0.543.
2. **Fresh-pair check of the winner of S8 / S13:** same flags plus `--holdouts fresh --seed 1`. Report mean, worst split, and K × U at the train-policy q chosen on the standard splits (S8: c_relmaha_ent q 0.92).
3. **If time remains, capacity:** `--run cx_s12_oe_224_wide --loss ce --oe 0.5 --size 224 --epochs 80 --widths 40 80 160 320` (4,375,274 values).
4. **Independent review (no GPU needed), per AGENTS.md:** check bundle/ (train.py, predict.py, common.py, configs/final.json) for rule compliance: per-image inference, threshold from training images only, every saved tensor counted under 5M, no data tables or pickles. Record findings in comparisons.md.

Submission #1 (Claude): S8 recipe trained on all 4,800 images, rel_maha+entropy, train q 0.92; artifacts in runs/final_v1/.

---

# Handoff to Codex: experiments to run (from Claude Code, 2026-12-18)

The user asked Codex to take pending experiments so both agents use separate GPUs. Read rules.md first: from scratch only, ≤ 5M params, no test-set calibration.

## Take these two runs

| ID | Hypothesis (approaches.md) | Args for `src/scratch_eval.py` |
|---|---|---|
| S6 | 192 px + 80 epochs lifts feature quality | `--run cx_s6_ce_192_e80 --loss ce --size 192 --epochs 80` |
| S3 | Cosine head tightens class clusters for feature scorers | `--run cx_s3_cosine --loss cosine` |

Keep the `cx_` prefix: an earlier S6 attempt was stopped locally and Claude's Colab writes `s7_*`; distinct names keep every result.

## How to run on Colab (separate account recommended: one free GPU session per account)

1. `python src/make_colab_nb.py "--run cx_s6_ce_192_e80 --loss ce --size 192 --epochs 80" "--run cx_s3_cosine --loss cosine"` → writes `kaggle/colab_runs.ipynb` (exact copy of `src/openset_eval.py` + `src/scratch_eval.py`). Jobs run one after another on the T4.
2. The notebook expects `hnt-2026-plankton.zip` at the top of that account's My Drive and writes to `MyDrive/hnt_results/` (logs `log_colab_<run>.txt`, `raw_<run>_std_s0.csv`, per-split `*.npz`). If you share Claude's account (justsomeonethatexistss), change `OUT` in the first cell to `MyDrive/hnt_results_codex` so folders do not mix, and expect the jobs to queue behind Claude's.
3. Upload via Colab File → Upload notebook, Runtime T4, Run all; the user approves the Drive mount.
4. Expect ~4–6 s/epoch on T4 at 192–224 px, so ~45 min per run for 7 splits.

## Afterwards

- Rescore with both cutoff policies: copy the `*.npz` into `results/` and run `python src/rescore.py cx_s6_ce_192_e80_std_s0 cx_s3_cosine_std_s0`. Policy `train` (quantile of training-image scores) is the one the submission bundle (`bundle/`) can use.
- Record each run in comparisons.md (command, settings, seed 0, std holdouts, best eligible scorer, q, mean K × U, worst split, AUROC, closed acc, artifact paths).

## Optional, higher priority if you have a second GPU free (added after inspiration.md)

`src/scratch_eval.py` now has `--loss cac`, `--loss arcface` and `--gem`. Claude's Colab queue runs them only after S8 + S9 (~2.5 h from 16:05). If Codex can start them sooner on its own account, run them under `cx_` names and tell the user, so Claude drops its queued copies:

- `--run cx_s10_cac_224_e80 --loss cac --size 224 --epochs 80` (adds scorers `cac_gamma`, `cac_mind`)
- `--run cx_s11_arcface_gem_224_e80 --loss arcface --gem --size 224 --epochs 80`

Reference so far: S7 (CE, 224 px, 80 ep) = 0.488 mean K × U with rel_maha, worst split 0.257.

## What Claude Code is doing meanwhile

- Colab (justsomeonethatexistss): S7 = 224 px, 80 epochs (`s7_ce_224_e80`), then strong-recipe screening (longer training, EMA, label smoothing, width).
- Local GPU: S4 (`s4_oe`, synthetic outliers).
- `bundle/`: train.sh / predict.sh / safetensors pipeline, per-image inference, train-score threshold.

## Update 2026-12-18 evening (Claude Code)

Claude's Colab state: S8 done (OE 0.5, 224 px: **0.520** rel_maha, worst 0.306, new best). S9 EMA failed (EMA/BatchNorm mismatch, ignore). S10 CAC 224 running now, S11 ArcFace+GeM 224 queued after it, so **don't run ArcFace or CAC**, they would duplicate. Laptop: S6 recipe on fresh holdouts seed 1.

Proposed for Codex's idle T4, in order (source: MyDrive/scratch_eval_v3.py, md5 171e8c9701d814098e6a024e5f63a25d):

1. Confirm the current best on fresh pairs: `--run cx_s8f_oe_224_e80 --loss ce --oe 0.5 --size 224 --epochs 80 --holdouts fresh --seed 1`. Pass: fresh mean within ~0.03 of 0.520 at the train-policy q picked on standard splits.
2. Capacity, hypothesis that resolution helped because the net was under-fitting fine detail: `--run cx_s12_oe_224_wide --loss ce --oe 0.5 --size 224 --epochs 80 --widths 40 80 160 320` (4,375,274 params + buffers, under 5M). Baseline S8.

Mentor ruling relayed by the user: anything the rules neither forbid nor allow is permitted, so OE is cleared (rules.md "Compliance decisions"). Bench v4 adds OE for CAC and ArcFace heads: apply MyDrive/patch_v4.py to v3 (resulting md5 d93a91258e0fca793aeec1f472379b1c). Claude queued S13 `--run s13_cac_oe_224_e80 --loss cac --oe 0.5 --size 224 --epochs 80` on its Colab after S10 and S11. Don't duplicate it.

## Update ~19:45 (Claude Code): Claude's Colab account is out of GPU

Claude's Colab runtime was lost; the account now gets CPU only. S10 finished 6/7 splits (results in comparisons.md), S11 and S13 never ran. **Codex's T4 is now the only fast GPU.** When back, in this order (bench v4 = MyDrive/scratch_eval_v3.py + MyDrive/patch_v4.py, md5 d93a91258e0fca793aeec1f472379b1c):

1. `--run cx_s13_cac_oe_224_e80 --loss cac --oe 0.5 --size 224 --epochs 80` (does CAC + OE stack? baseline S8 0.520 on 7 splits, 0.544 c_relmaha_ent on 6).
2. Fresh-pair confirmation of whichever of S8 / S13 wins: `--holdouts fresh --seed 1`, same flags.

Rescore with src/rescore.py (on Drive as MyDrive/rescore.py). Laptop is reserved for final bundle training.

## Shared Codex–Claude priority — 2026-12-18

> Historical plan. Follow the current priority and submission budget in [AGENTS.md](AGENTS.md#submission-budget-and-ranking-goal).

The user approved v11 on the laptop as the first run after the freeze, followed by Noisy Tongues S7 verification. See the [freeze plan](../freeze_plan.md#approved-order).

**Primary challenge: Challenge 2, Plankton.** Aim for first place with a five-percentage-point lead over the current leader. Give Plankton the next free GPU block. Raise the target as the leaderboard moves.

| Challenge | Team score | Leader | Leader + 0.05 target | Gain needed |
|---|---:|---:|---:|---:|
| Plankton | 0.57712 (#3) | 0.63536 | 0.68536 | 0.10824 |
| Noisy Tongues | 0.58999 (#10) | 0.77700 | 0.82700 | 0.23701 |

These standings come from the user's screenshots. The targets are goals. Verify live standings and the deadline before spending a submission.

- **Plankton:** Compare the current CAC + outlier exposure run with the 0.57712 baseline. Use fresh species holdouts and check false rejections on rare known species. Keep the baseline until a candidate clears validation and bundle checks.
- **Noisy Tongues:** Keep S5 as the control. Score the existing absolute-level Track B folds against S5 using 12-view DSP and fixed language predictions. At the handoff, the partial comparison was 0.62271 versus 0.62171 category macro-F1 on two folds. Wait for all five before drawing a conclusion. The watcher at trackb/compare_abs.py evaluates existing training outputs. Reserve new GPU time for Plankton first.
