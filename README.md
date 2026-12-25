# HNT Kaggle 2026 — Plankton, Noisy Tongues, Tifinagh OCR

Solutions, experiment records and tooling for the three Hack&Train 2026 (HnT) Kaggle challenges, built by team **bsbsnaw** (Farouk Abdelmoumene).

Each challenge was an offline, from-scratch modelling task with strict submission rules: no pretrained weights, no external data, deterministic per-item inference, and a parameter cap. This repository holds the source code, configuration, reports and experiment logs for all three. Competition data, trained weights and submission bundles are deliberately not included (see [What is not here](#what-is-not-here)).

## Results

| Challenge | Task | Metric | Best recorded public score | Folder |
|---|---|---|---|---|
| 02 – Plankton | Open-set image classification (14 known plankton types + *unknown*) | F1-based (higher is better) | **0.58129** | [`challenge-02-plankton/`](challenge-02-plankton/) |
| 04 – Noisy Tongues | Language + topic classification from noisy audio | 0.4 × language macro-F1 + 0.6 × category macro-F1 (higher is better) | **0.64105** | [`challenge-04-noisy-tongues/`](challenge-04-noisy-tongues/) |
| OCR – Tifinagh | Printed Amazigh Tifinagh transcription | mean per-image min(1, 0.6·CER + 0.4·WER) (lower is better) | **0.37043** | [`challenge-ocr-tifinagh/`](challenge-ocr-tifinagh/) |

Scores are public leaderboard values at submission time, not final standings. A summary written for reviewers is in [JURY_README.md](JURY_README.md).

## Layout

```
.
├── JURY_README.md              # short summary of each challenge and result
├── freeze_plan.md              # competition-freeze review plan and score targets
├── claude_code_next_run.md     # handoff: next planned runs
├── challenge-02-plankton/      # code (src/, bundle/), runs, results, comparisons.md, rules.md
├── challenge-04-noisy-tongues/ # code (grouped_01..03, trackb, submission_*/bundle), comparisons.md, postmortem.md
└── challenge-ocr-tifinagh/     # baseline.py, train_aug.py, rescue.py, infer.py, tools/, runs/, SUBMISSIONS.md
```

Each challenge folder keeps its own working notes: `comparisons.md` (chronological experiment record with commands, metrics and decisions), `rules.md`/`RULES*.md` (competition constraints), `approaches.md` (candidate designs), plus handoff notes for the coding agents that executed the runs.

## How the work was done

All models were trained from scratch on the competition training data, using a small set of coding agents (Claude Code, Codex, and others) working under a supervisor–implementer discipline: every candidate needed a hypothesis, a baseline, a validation plan and a recorded decision before it was submitted. `AGENTS.md` / `CLAUDE.md` in each folder describe that workflow.

Highlights:

- **Plankton** – a compact ResNet under the 5M-parameter cap, with open-set rejection (relative Mahalanobis, entropy) calibrated on training data only, and leave-two-species-out validation to simulate unseen species.
- **Noisy Tongues** – several complementary views (log-mel x-vector, Track B category heads, DSP augmentations) blended across seeds and views; the largest gain came from re-weighting the rare languages (Spanish, Zulu).
- **Tifinagh OCR** – a CTC CNN + bidirectional GRU baseline, augmented with faint/stacked text, plus line detection and a multi-view "rescue" preprocessor for skewed, low-contrast test images.

## What is not here

The working folders total ~43 GB. Excluded on purpose:

- **Competition data** – belongs to the organizers; download it from Kaggle after accepting the rules (e.g. `kaggle competitions download -c hnt-ocr-the-case-of-the-missing-tifinagh -p data`).
- **Model weights** (`.safetensors`), cached features (`.npy`/`.npz`), submission bundles (`.zip`) and media (`.png`, `.opus`, `.wav`).
- **Caches and scratch output** (`__pycache__`, `cache/`, `tmp/`) and bulk per-image prediction dumps.

The `.gitignore` files encode the same policy for future commits. Training scripts are included; with the data downloaded, the pipelines can be rebuilt from here.

## Environment

Windows 11 workstation plus Kaggle/Colab GPUs; Python 3.11, PyTorch with CUDA (RTX 3070 Laptop GPU for local runs), NumPy, SciPy, pandas, scikit-learn, SoundFile (Challenge 04), safetensors. Per-challenge dependencies are in the `requirements.txt` files where present.
