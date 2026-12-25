# Competition rules — working summary

This summary was compiled from the Kaggle Overview, Data and Rules pages as recorded in `README.md` and `prompt.md`. It is not the official text. **Re-read the Rules tab before doing anything that could break them**: https://www.kaggle.com/competitions/hnt-ocr-the-case-of-the-missing-tifinagh/rules

## Hard constraints we followed

- **No pretrained weights and no external training data.** All models in `runs/` are trained from random initialization on the competition's 11,500 training images only.
- **No search for hidden test transcriptions.** Test images were used only for label-free diagnostics: aspect, contrast, empty counts, and contact sheets. They were never used for training, fitting or tuning.
- **External 39K set** (`data/external/`, Apache-2.0) is evaluation-only. It must never be used for training or tuning.
- **Fonts and synthetic rendering:** treat them as external data unless the organizer rules otherwise in writing.
- **Character language model or lexicon:** the rules mention "no data tables / no lookup". Confirm with the organizer before packaging any fitted prior.

## Submission format

- UTF-8 CSV with the header `image,text`. Every ID in `data/sample_submission.csv` must appear exactly once.
- **No empty text.** Kaggle reports empty cells as null values and rejects the file.
- Kaggle allows 5 submissions per day. Select 2 final submissions before the deadline.
- Deadline: **2026-12-19 12:00 CET (11:00 UTC)**.

## Verification (needed to be prize-eligible)

- Submit a ZIP of code plus weights. Its SHA-256 goes in the Kaggle submission description.
- The ZIP contains `train.sh`, `predict.sh`, the Python sources, `requirements.txt`, and the exact checkpoint at `weights/model.safetensors`.
- `predict.sh` takes `DATA_DIR`, `TEST_CSV`, `WEIGHTS_DIR` and `OUT_CSV`. Predictions must be per-image deterministic: identical when the ID list is shuffled or only part of the images are present.
- `train.sh` takes `DATA_DIR`, `OUT_DIR` and `SEED`; `ALL_DATA=1` trains on all rows.
- No explicit parameter cap was found. The model has 667,485 parameters.

## Metric

- Mean per image of `min(1, 0.6*CER + 0.4*WER)`, after NFC and whitespace collapse. Lower is better, and an empty prediction scores 1.
- The Rules page also mentions plain CER, so exact parity with the organizer's scorer is unverified. Report CER, WER and the weighted score.
