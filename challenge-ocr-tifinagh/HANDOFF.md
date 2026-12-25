# HANDOFF — HnT Dha OCR: The Case of the Missing Tifinagh

Status as of 2026-12-19 about 08:10 CET. The deadline is **12:00 CET (11:00 UTC) on 2026-12-19**.
Kaggle competition slug: `hnt-ocr-the-case-of-the-missing-tifinagh`.

Read in this order:
1. `HANDOFF.md` (this file).
2. `RULES.md`.
3. `README.md` (task, data, metric, original baseline).
4. `prompt.md` (the full experiment log with every number, newest Claude entries near the end, Codex review at the bottom).

## 1. Task and metric (short)

- Input: one PNG of printed Amazigh Tifinagh. Output: one string per image. Read each line left to right and join the lines top to bottom with a single space.
- Score: mean over images of `min(1, 0.6*CER + 0.4*WER)`, after NFC normalization and whitespace collapse. **Lower is better.** An empty prediction scores 1.0.
- **Kaggle rejects empty text as null** ("Submission contains null values"). Every row needs non-empty text. `infer.py` fills empties with `FILL_EMPTY = "ⴰ ⴰ ⴰ ⴰ"`.
- Local scorer: `python competition.py score REF.csv PRED.csv`. Format check: `python competition.py check data/sample_submission.csv PRED.csv`.
- Public leaderboard target seen at about 05:00 CET: **0.22477** (Overfeeters). Public/private split is about 35/65.

## 2. Current best model (submitted)

| Item | Value |
|---|---|
| Checkpoint | `runs/aug_b/epoch8/model.safetensors`, sha256 `ac2baa0199edba469db5776e6beab559cfcdc15a9479181474f68afac7b8c144` (667,485 params) |
| Architecture | CNN, then a 2-layer BiGRU, then CTC. Input height 32, stride 4, max width 1536. Trained from scratch on competition data only. |
| Training | `train.sh`, three stages: `baseline.py` control for 3 epochs, then `train_aug.py` aug_a for 6 epochs, then aug_b for 8 epochs. Degradation and multi-line-stacking augmentation. |
| Inference recipe | **R3** in `infer.py`. Views v0, v1, v3 and v6 (densest band) on every image, plus v4/v5 (forced 2 or 3 lines) when width/height ≤ 3.5. Per image, keep the view with the highest mean char logp + 0.2·sqrt(char frames). Empty outputs are filled. |
| Bundle submitted | `runs/bundles/cand_augb_e8_r3f.zip` (sha256 in `runs/bundles/cand_augb_e8_r3f.zip.sha256`) |
| Frozen CSV | `runs/cand_augb_e8_r3f/submission.csv`, sha256 `ffccc0fc79423953a8a37257b5aebdc8355d58eb3d192eb916e659ec870a93ad` |
| Replays | Full, shuffled and physically halved replays from the unzipped bundle. Reports are in `runs/replay_augb_e8_r3f/out/report.json`. |
| Public score | **0.41609** (Kaggle ref 60099132), 4th of 13 at 07:05 UTC; leader 0.22477 |

Earlier verified bundles:
- R2: `runs/bundles/cand_augb_e8_r2.zip`, sha `5415c136…6aec`.
- R3 without the empty fill: `cand_augb_e8_r3.zip`.

Both produce empty rows, so Kaggle would reject them as-is.

## 3. Benchmarks (all local; lower is better)

| Set | What | aug_b e8 + R2 | aug_b e8 + R3 |
|---|---|---:|---:|
| clean holdout (1,380) | seed-42 split, real images | 0.0132 | 0.0121 |
| stress dev (1,380) | synthetic corruption of dev-half originals | 0.0654 | 0.0634 |
| dev hard (690) | multi-line composites (1–3 lines) | 0.5058 | 0.4993 |
| dev faint (690) | very faint multi-line composites | 0.6512 | 0.6352 |
| sealed final (1,380) | used once, at the finalist lock | 0.0578 | (not scored) |
| external 39K originals (578) | other fonts, clean, evaluation only | 0.2953 | 0.2953 |
| external 39K stress (322) | our corruption pipeline on 39K | 0.5123 | 0.5058 |

Tools:
- Paired bootstraps: `tools/paired_recipes.py`, `tools/score_r3.py`, `tools/ext_lines.py`.
- External data: `data/external/` (HF `Tamazight/Tifinagh-OCR-39K`, Apache-2.0). **Never train or tune on it.**

## 4. What did not work (do not repeat without new evidence)

- Morphological-closing background, spot suppression, scratch removal, split_tall, adaptive projection floor: all worse.
- Forced-line views on every image: hurt clean. They are only safe behind the aspect gate.
- Widening the gate to 5: hurt clean and stress dev.
- Relaxed-blank CTC decoding for empty outputs: no better than a constant placeholder.
- All-data refit (`runs/refit_all`, sha `29bebd4a…c106`): no significant external change. It stays a challenger only.

## 5. Biggest remaining errors (where the gain is)

1. **Multi-line segmentation.** 63% of test images have width/height ≤ 3.5, and test median aspect is 2.90 against 6.82 in train. On multi-line dev the worst failures are segmentation:
   - The denoised ink map shows readable, tilted lines.
   - But noise fills the row projection, so the whole image becomes one band squashed to 32 px. See `tools/triage_multiline.py`.
   - Fix idea: compute the band mask after stronger denoising or a connected-component size filter, and deskew from component geometry. It is inference-only, so it can be tested on dev hard and dev faint.
2. **Empty and short outputs on test.** 250 of 6,800 decode empty (filled with the placeholder), and about 1/3 of outputs are under 15 characters. Many empties have no recoverable text; some lose visible text to band logic.
3. **Font shift.** On clean external images error is 0.295, against 0.013 on our holdout. It is mostly substitutions; the top confusion is ⵏ read as ⵊ. Synthetic rendering with other fonts probably counts as external data. **Do not do it without a written organizer ruling.**
4. **Beam search or a character LM:** deferred. Error analysis has not shown that decoding is the bottleneck.

## 6. How to reproduce

```powershell
pip install -r requirements.txt
kaggle competitions download -c hnt-ocr-the-case-of-the-missing-tifinagh -p data
python -m zipfile -e data/hnt-ocr-the-case-of-the-missing-tifinagh.zip data
python competition.py audit data
python tools/stress.py --data data --out data/stress
python tools/stress_hard.py --data data --out data/stress
python tools/stress_faint.py --data data --out data/stress
python infer.py --data data --test-csv data/sample_submission.csv --weights runs/aug_b/epoch8 --output runs/check.csv --recipe R3
python competition.py check data/sample_submission.csv runs/check.csv
```

- `runs/check.csv` should be byte-identical to `runs/cand_augb_e8_r3f/submission.csv`.
- The stress manifests are deterministic. Compare `manifest_sha256` in `data/stress/*summary.json` after regenerating.
- On Windows, a bare `bash` can resolve to the WSL stub. Use Git Bash: `C:\Program Files\Git\usr\bin\bash.exe`. For replays, `tools/replay.py` reads the `REPLAY_BASH` environment variable.
- Verification for any new candidate:
  1. `bash tools/make_bundle.sh NAME WEIGHTS RECIPE`.
  2. Unzip the bundle into a fresh folder.
  3. Run `tools/replay.py --bundle ... --reference FROZEN.csv`. Require 0 mismatches on full, shuffled and half runs.
  4. Put the ZIP sha256 in the Kaggle submission description.

## 7. Submission log

| # | Time (UTC) | File | Result |
|---|---|---|---|
| 1 | 06:24 | `runs/cand_augb_e8_r3/submission.csv` (R3, empties left blank) | **ERROR: "Submission contains null values"**, no score. It counted against the daily limit. |
| 2 | 07:04 | `runs/cand_augb_e8_r3f/submission.csv` (R3 + fill) | **public 0.41609**, 4th of 13. Details in `SUBMISSIONS.md`. |
