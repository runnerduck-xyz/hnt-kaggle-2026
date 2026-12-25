# HnT Dha OCR

The task is to transcribe printed Amazigh Tifinagh from PNG images. The normalized output is one Unicode string per image. Read each line left to right, then join lines in top-to-bottom order with a space. Kaggle displayed a deadline of **December 19, 2026 at 12:00 CET** (11:00 UTC). [Competition overview](https://www.kaggle.com/competitions/hnt-ocr-the-case-of-the-missing-tifinagh)

## Data and evaluation

- The official CSVs contain **11,500 training images** and **6,800 test images**. Training labels have 31 distinct glyphs and a space, range from 1 to 89 characters, and have a median length of 35 characters. All 11,500 normalized transcriptions are distinct. Labels have no explicit line breaks.
- The data contains examples of rotated text, inverted foreground polarity, changing backgrounds, scan artifacts, and clipped glyphs. A decoder needs to recover word boundaries as well as characters.
- In a seeded sample of 500 images per split, the median width-to-height ratio fell from 6.82 (train) to 2.90 (test). Median local contrast fell from 110 to 20 on the 8-bit grayscale scale. Contrast here is the 95th percentile absolute difference between the thumbnail and its radius-5 Gaussian-blurred background. The preview also shows severe blur, dark backgrounds, lower-resolution text, and multiple clipped lines in test. See [audit.json](runs/audit/audit.json) and [visual_shift.json](runs/audit/visual_shift.json).
- The Overview specifies mean per-image `min(1, 0.6 × CER + 0.4 × WER)`. CER uses Unicode characters, including normalized spaces. WER uses space-separated words. Normalize with NFC, collapse whitespace and align rows by `image`. An empty or missing prediction scores 1.0 for its reference image. The Rules page separately refers to CER. The local scorer reports the weighted value and both individual rates. Organizer scorer parity remains unverified. [Overview](https://www.kaggle.com/competitions/hnt-ocr-the-case-of-the-missing-tifinagh/overview) · [Rules](https://www.kaggle.com/competitions/hnt-ocr-the-case-of-the-missing-tifinagh/rules)
- Submit UTF-8 CSV with the exact header `image,text` and every sample ID exactly once. Kaggle allows five submissions per day and selection of two finalists. [Data](https://www.kaggle.com/competitions/hnt-ocr-the-case-of-the-missing-tifinagh/data) · [Rules](https://www.kaggle.com/competitions/hnt-ocr-the-case-of-the-missing-tifinagh/rules)

## First experiment

The baseline removes low-frequency background, normalizes foreground polarity, deskews the image, and joins estimated text bands into a strip in reading order. A compact CNN with a bidirectional GRU learns a character sequence with CTC. It uses the competition training data and starts from random weights.

The seed-42 development split is 10,120 training and 1,380 validation rows. All glyphs occur in the fitting partition. The baseline reads pixels only. In this split, 628 of the 1,157 validation targets with four or more words share a consecutive four-word span with the fitting targets. Before evaluating any language model or lexicon, build a second split with similar passages grouped together and measure the remaining overlap.

### First epoch

| Validation slice | Images | Weighted error | CER | WER |
| --- | ---: | ---: | ---: | ---: |
| All held-out images | 1,380 | 0.0397 | 0.0264 | 0.0601 |
| Local contrast above 50 | 1,201 | 0.0199 | 0.0110 | 0.0332 |
| Local contrast at most 50 | 179 | 0.1727 | 0.1298 | 0.2407 |
| Local contrast at most 20 | 21 | 0.4653 | 0.4062 | 0.5540 |
| Aspect ratio at most 2.90 | 142 | 0.0966 | 0.0684 | 0.1389 |

Contrast slices overlap. The 24-image test smoke run matched all IDs and returned two empty transcriptions. Predictions replayed exactly with all 24 IDs shuffled and with only 12 PNGs physically present. The first-epoch checkpoint and matching holdout CSV are preserved in `runs/baseline/epoch1`. [First validation report](runs/baseline/first_validation.json)

First compare the control against a low-contrast and blur augmentation run using the same seed and model. Report the ordinary holdout and the lowest-contrast holdout stratum. Only 21 validation images reach the test median contrast of 20 or below, and only seven also reach the test median aspect ratio of 2.90 or below. Use the real-image slices as diagnostics and add a larger, fixed synthetic stress set for model selection. Inspect low-contrast input failures and line order before tuning the decoder. The contest provides image-level transcriptions without row coordinates. Keep the text intact when constructing synthetic corruptions used for supervised training.

## Local commands

Run from this folder with the archive extracted into `data`. The nested Kaggle folders (`train/train` and `test/test`) and the flat verification folders are both supported. Install the dependencies in `requirements.txt` in the environment that has working CUDA PyTorch.

```powershell
kaggle competitions download -c hnt-ocr-the-case-of-the-missing-tifinagh -p data
python -m zipfile -e data/hnt-ocr-the-case-of-the-missing-tifinagh.zip data
```

```powershell
python competition.py audit data
python baseline.py train --data data --output runs/baseline --seed 42
python competition.py score runs/audit/validation_reference.csv runs/baseline/validation.csv --profiles runs/audit/validation_profiles.json
python baseline.py predict --data data --test-csv data/sample_submission.csv --weights runs/baseline --output runs/submission.csv
python competition.py check data/sample_submission.csv runs/submission.csv
```

Training writes validation predictions and epoch metrics in the run directory, saving the best checkpoint by weighted score. Inference on a development checkpoint is suitable for the pipeline check. For a final run, set the epoch count from the validation experiment before refitting all 11,500 rows, and use the same configuration from `train.sh`.

## Verification

The organizer wants a SHA-256 digest of the code-and-weights ZIP in the Kaggle description. Include `train.sh`, `predict.sh`, both Python files and the dependencies, and place the exact prediction checkpoint under `weights/model.safetensors`. Keep any external dependency disclosures in the solution description. The baseline has no external training data or pretrained weights.

`train.sh` accepts `DATA_DIR`, `OUT_DIR`, and `SEED`. Its all-data default recipe is 15 epochs. `predict.sh` accepts `DATA_DIR`, `TEST_CSV`, `WEIGHTS_DIR`, and `OUT_CSV`. Prediction uses the requested IDs and a fixed one-image batch, so the runner can replay the same model against a shuffled or partial list. Verify full, shuffled, and half-set output parity against the frozen submission before hashing. Compare by image ID. Keep the archive matching the digest. [Verification rules](https://www.kaggle.com/competitions/hnt-ocr-the-case-of-the-missing-tifinagh/rules)
