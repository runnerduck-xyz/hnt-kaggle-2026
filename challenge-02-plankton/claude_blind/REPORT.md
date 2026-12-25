# Blind reference solution — HnT 2026 plankton, open-set (Challenge 2)

Built only from `Challenge 2/data/` (train/, test/, train.csv, test.csv, sample_submission.csv). I did not open any other team file, and I used no web sources.
Everything is trained from scratch (random init). No pretrained weights or external data were used. Test images were used only for the final per-image prediction.

## Result summary

| item | value |
|---|---|
| Validation K × U (π = 0.30 unknown share, 2 simulated splits, chosen score and q) | **0.278** (K = 0.580, U = 0.481) |
| same at π = 0.20 / 0.40 | 0.239 / 0.298 (mean over π: 0.272) |
| Closed-set 14-class held-out (20 %, TTA) | acc 0.880, macro-F1 0.844 |
| Saved values (all `.safetensors`) | **2,815,791** (model 2,812,206 + prototypes 3,584 + threshold 1) |
| Predicted unknown share on test | **43.9 %** (1,318 / 3,000) |
| Train time (final pipeline = calib run + full run) | 2,573 s + 2,781 s on a shared RTX 3070 Laptop (4 runs at once). In a solo 1-epoch smoke test, the first epoch took 11–14 s, including warm-up |
| Invariance check | shuffled test order: 0 / 3000 mismatches; random half: 0 / 1500 mismatches |

Validation numbers are on simulated unknowns, using held-out *training* classes. The real unseen taxa may be easier or harder. Split A gives K×U 0.21 and split B gives 0.35, so the variance between splits is large.

## Recipe
* **Input**: grayscale PNG, resized to 128×128 (PIL bilinear) and normalised with fixed constants (mean 0.70, std 0.18).
* **Model**: ResNet-18-style network at half width. Stem: 2× conv3x3, 32 ch, stride 2. Four stages of 2 BasicBlocks each, widths 32/64/128/256. Then GAP, dropout 0.2, linear 14. 2.81 M values.
* **Training**: 50 epochs, SGD with Nesterov momentum 0.9, lr 0.1, batch 128, 3-epoch warm-up then cosine schedule, wd 5e-4 (no decay on BN or bias), AMP.
  The EMA of weights and BN buffers uses decay min(0.996, (1+t)/(10+t)). The EMA model is the one saved.
  Class-rebalanced sampling: class mass ∝ n_c^0.5. Plain cross-entropy with no label smoothing.
* **Augmentation (GPU)**: any rotation (0–360°), random flip, zoom 0.8–1.25, aspect ±10 %, shift ±10 %. Rotations are background-filled with the median of the image border.
  Also contrast ×0.75–1.3, brightness ±0.06, Gaussian noise σ ≤ 0.02, and random erasing to background (p = 0.25).
* **Inference (per image)**: average features and logits over 8 dihedral TTA views. The class is the argmax of the averaged logits.
  **Open-set score** = maximum cosine similarity between the image's 256-d feature and the 14 class-mean prototypes. The prototypes are the means of TTA features over the training images.
  If the score is below the threshold, the label is 14. Prototypes and threshold are frozen `.safetensors` values. BN runs in eval mode and the computation is fp32, so no test statistics are involved.

## Validation protocol (training data only)
1. **Simulated open-set splits.** I held out 3 known classes as "unknowns", one from each frequency tier: split A = {1, 4, 12} and split B = {6, 10, 13}.
   For the remaining 11 classes, a stratified 20 % is held out as known validation. The model trains on the other 80 % of those 11 classes.
2. **Evaluation set** = held-out known images + all images of the held-out classes. Unknown share π ∈ {0.2, 0.3, 0.4} is simulated by re-weighting the unknown samples.
   K = macro-F1 over the 11 known labels, with unknowns counting as FP/FN. U = F1 of label 14.
3. **Threshold rule.** The threshold is set as q = the fraction of held-out *known* images rejected. One common q is chosen to maximise mean K×U over both splits and all three π values.
   Candidate scores (`runs/eval_AB.txt`, `runs/eval_scores_commonq.txt`):

   | score | AUROC A / B | best common q | K×U π=.3 | mean K×U |
   |---|---|---|---|---|
   | MSP | 0.594 / 0.638 | 0.34 | 0.248 | 0.242 |
   | max logit | 0.478 / 0.641 | 0.17 | 0.229 | — |
   | energy | 0.473 / 0.636 | 0.19 | 0.223 | — |
   | Mahalanobis (tied) | 0.509 / 0.741 | 0.17 | 0.210 | 0.206 |
   | **max-cos to prototypes** | 0.572 / 0.786 | **0.26** | **0.278** | **0.272** |
   | z(MSP)+z(Maha) | 0.568 / 0.823 | 0.20 | 0.293 | 0.286 |

   I chose max-cos with q = 0.26. It is simpler than the z-combination, and that combination's +0.014 gain is within split noise.
   Caveat: q and the score were selected on the same two splits, so 0.278 is slightly optimistic.
4. **Moving the threshold to the final model (no test data).** A 14-class *calibration run* trains on a stratified 80 %. Its threshold is the 0.26-quantile of its held-out-known cos scores (0.9435).
   That value is then quantile-matched onto the final model using training-image scores. r = the fraction of the calibration run's own training images scoring below 0.9435, which is 0.281.
   The final threshold is the r-quantile of the final model's scores on its own training images: **0.93647**.
   I checked this across runs (splitA/splitB/calib). Raw cos thresholds transfer with errors of 0.008–0.021. Quantile-matched thresholds transfer with errors of 0.001–0.003, which is about 5–10× better.

## Observations / caveats
* The predicted unknown share on test is **43.9 %**. Simulation would predict about 35 % if π = 0.3. The test-time label counts for the known classes are roughly flat, at 45–183 per class.
  By comparison, training has 90 images per class for classes 8/9/12/13 and 660 for 0/1/5/6. This hints that the test known classes are closer to balanced than training, and/or that their images score lower than training-distribution images.
  I did **not** adjust anything from this, because the rules forbid tuning on test.
* The model is under-trained: 50 epochs, with final train accuracy under augmentation of 0.82. The schedule was cut short because the GPU was shared.
  An 80-epoch rerun was started and then aborted for time; its logs are in `runs/aborted_logs/`.
  An earlier attempt was also aborted (also in `runs/aborted_logs/`): torch AveragedModel EMA without warm-up kept about 6 % of the random init and gave collapsed validation predictions. I replaced it with a warm-up EMA.
  Longer training, a larger resolution, and an ensemble within the 5 M budget are the obvious next steps.
* Near-OOD is hard here. For split A (held-out classes 1, 4, 12), every score has AUROC ≤ 0.6.

## Files
* `bundle/train.sh`, `bundle/predict.sh`, `bundle/src/{common,train,protos,calibrate,predict,eval_osr}.py`
* `bundle/weights/{model,prototypes,threshold}.safetensors` (the only saved state)
* `submission.csv`: final predictions (3000 rows, ids in sample_submission order)
* `runs/`: validation runs (splitA, splitB), calib and full runs, logs, and evaluation outputs
* `src/feat_scores.py`: the score-comparison experiment. `check_invariance.py`: the shuffle/half test.

## Exact commands (Git Bash, from `claude_blind/`)
Environment: Python (anaconda env `lawly`), torch 2.5.0 + CUDA, safetensors 0.8.0.
```bash
# validation runs (all launched concurrently; cache_dir only speeds up image loading)
cd src
python train.py --data_dir ../../data --out_dir ../runs/splitA --cache_dir ../cache --epochs 50 --ema 0.996 --holdout_classes 1,4,12 --val_frac 0.2
python train.py --data_dir ../../data --out_dir ../runs/splitB --cache_dir ../cache --epochs 50 --ema 0.996 --holdout_classes 6,10,13 --val_frac 0.2
python train.py --data_dir ../../data --out_dir ../runs/calib  --cache_dir ../cache --epochs 50 --ema 0.996 --val_frac 0.2
python train.py --data_dir ../../data --out_dir ../runs/full   --cache_dir ../cache --epochs 50 --ema 0.996 --val_frac 0
for r in splitA splitB calib full; do python protos.py --run ../runs/$r --data_dir ../../data --cache_dir ../cache; done
python eval_osr.py ../runs/splitA ../runs/splitB          # -> runs/eval_AB.txt
python calibrate.py --calib_run ../runs/calib --final_run ../runs/full --q 0.26 --out_dir ../bundle/weights
cp ../runs/full/model.safetensors ../runs/full/prototypes.safetensors ../bundle/weights/
cd ..
# packaged equivalent of the training steps above (calib + full + prototypes + threshold):
DATA_DIR=$PWD/../data OUT_DIR=$PWD/bundle/weights SEED=0 bash bundle/train.sh
# inference
DATA_DIR=$PWD/../data TEST_CSV=$PWD/../data/test.csv WEIGHTS_DIR=$PWD/bundle/weights OUT_CSV=$PWD/submission.csv bash bundle/predict.sh
python check_invariance.py
```
`bundle/train.sh` was smoke-tested end to end with `EPOCHS=1`, and `predict.sh` ran on its output. The epoch-0 loss matched the real calibration run exactly (2.6213).
The full 50-epoch `train.sh` was not re-run as a single job. The shipped weights come from the identical per-step commands above.
