# Plankton handoff for Nabil

Extract `Challenge_2_Nabil_project.zip`, then extract `Challenge_2_Nabil_final_update.zip` into the same directory so it updates this guide and `comparisons.md` and adds the baseline seed-1 artifacts. `Challenge_2_Nabil_Colab_runs.zip` holds the full v6, v7, and v10 seed-0 runs and the v12 seed-1 run. Extract it into `runs/` to keep those runs alongside the local copies. Read AGENTS.md, rules.md, and comparisons.md before running anything. Earlier plans in HANDOFF_codex.md include superseded jobs.

Extract hnt-2026-plankton.zip into data/ so data/train.csv and data/test.csv sit beside data/train/ and data/test/. Use the official competition archive supplied separately in Drive.

Use Python 3.11 or 3.12 on the Mac for CPU inference, bundle checks, and rescoring saved validation features:

    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r bundle/requirements.txt scikit-learn
    bash runs/check_submission.sh runs/final_v11_bgsub
    bash runs/check_submission.sh runs/final_v13_crop128

The v11 and v13 check logs already report zero shuffled and half-list mismatches. Repeat the checks on the Mac to verify the setup. The current predictor uses CPU when CUDA is unavailable. Run CUDA-only validation and training in a private Colab T4 opened from the Mac. Use a training-only archive there. On macOS, `cd data && zip -rq ../cx_train.zip train train.csv` creates one from the supplied data. Keep credentials out of project archives.

Keep v1 (public 0.57712) as the fallback. The owner paused Kaggle submissions. Obtain approval before a registered teammate submits. Verify both 0 mismatches checks and the exact bundle ZIP and SHA-256 before making any submission decision.

First, compare the completed seed-1 replicates if both are available. Check how much the predictions and thresholds move across seeds, then measure actual gains with training-only validation. Screen v1 vs. v11 with identical settings and two standard class pairs, using `src/scratch_eval.py` and toggling only `--bgsub`. Report known macro F1, unknown F1, their product, and the worst split at a shared train-quantile policy. Prioritize a gain in unknown F1 with stable known macro F1. Freeze the scoring method and quantile before confirming on fresh class pairs. Never calibrate, cluster, or learn from competition test images.

Run the first screen on Colab and read the `c_relmaha_ent` rows at `policy=train`, `q=0.92`. Both arms use a 40-epoch screen before any full recipe confirmation.

    python src/scratch_eval.py --run nabil_v1_screen --loss ce --oe 0.5 --epochs 40 --size 224 --seed 0 --splits 2
    python src/scratch_eval.py --run nabil_v11_screen --loss ce --oe 0.5 --epochs 40 --size 224 --seed 0 --splits 2 --bgsub
    python src/rescore.py nabil_v1_screen_std_s0 nabil_v11_screen_std_s0

Use only supplied training data and random initialization. Final model state stays under 5M values. Keep inference independent per test image. Pretrained runs in results/ are historical references and ineligible. The pretrained feature cache, duplicate extracted data, duplicate archives, Git metadata and Python caches are omitted.

Verify the downloads with `shasum -a 256 <filename>`.

| Archive | SHA-256 |
| --- | --- |
| `Challenge_2_Nabil_project.zip` | `e24a379410c2f1f219dbdf4dfd244c1739665f6e73bce199a78df2d9072e6151` |
| `hnt-2026-plankton.zip` | `b4e8b3f14df5e2e3c24665cbb307cb859b3d8733821b16d283d06654af251d1b` |
| `Challenge_2_Nabil_Colab_runs.zip` | `85bd76d1f7e1a8c592450d2d7b90e3017ab4a7cfd736e3bce16cb2757cf00cb9` |
