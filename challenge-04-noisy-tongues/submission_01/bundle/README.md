# Noisy Tongues submission_01

Use Bash with Python 3.11 on PATH. Tested environment uses PyTorch 2.5.0 with CUDA and bfloat16 support, NumPy 2.0.1, SciPy 1.17.1, SoundFile 0.14.0 with Opus support, and safetensors 0.8.0. Training requires a CUDA GPU. No downloads, external weights or test audio are required for training.

Run from the extracted bundle with paths to the supplied competition data.

```bash
export DATA_DIR=/absolute/path/to/data
export SEED=42
export OUT_DIR=/absolute/path/to/fresh_weights
bash train.sh
export WEIGHTS_DIR="$OUT_DIR"
export TEST_CSV="$DATA_DIR/test.csv"
export OUT_CSV=/absolute/path/to/submission.csv
bash predict.sh
```

For inference with the included weights, use WEIGHTS_DIR="$PWD/weights". The manifest may be an arbitrary subset in any order. Each row uses only its own waveform. Silent, missing or unreadable audio receives the training modes ar and education.

Training uses train.csv and train/ only. Exclude clips with peak absolute amplitude below 1e-10. The language networks use seeds SEED and SEED+1, 20,000 updates of 24 four-second crops, a 1,000-update linear warmup, cosine decay, label smoothing, mixing and masking. Language is the argmax of the average logits across both models and every overlapping four-second window on a two-second grid, including the end-aligned window. Category uses the last 12 outputs of three joint DSP MLPs fitted with seeds SEED through SEED+2, 24 epochs each. Select one category by argmax of the mean logits. No label bias or test-dependent calibration is used.
