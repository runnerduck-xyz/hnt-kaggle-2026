# grouped_03

See PLAN.md for the choices fixed before fitting. This run uses only the 3,113 training rows identified by the previous folds file. The training-only cache in grouped_02 is read as 80-band, 20 ms log-mel frames. No test files, pretrained networks, external data or submissions are involved.

## Running and monitoring

The original run started on 2026-12-18 from Challenge 4 with python -u grouped_03/train.py (PID 19620), python -u grouped_03/segments.py and python -u grouped_03/pipeline.py 19620 (PID 18568). The pipeline monitors that existing trainer and runs the category fit on CPU for each completed fold. It runs the required evaluation before deciding on optional CNN training. Check train.log, pipeline.log and their .err files. Each completed network has a JSON record with its seed, fold, number of updates, parameter count and elapsed GPU seconds including validation embedding as a separate field. The elapsed times include contention.

For a fresh rerun, copy the Python files into a new sibling folder. From Challenge 4 run python -u <folder>/segments.py and then python -u <folder>/pipeline.py. Without a PID the pipeline starts its own trainer. Do not start a second pipeline on the same run. If interrupted, after confirming both original processes have stopped, the same pipeline command resumes at completed model boundaries. An unfinished optimizer run restarts from the seed. The launcher uses resume.log for such training and optional.log for the CNN. Per-fold files with complete JSON records are reused. Avoid mixing environment or code versions in a resumed run.

## Inputs and fitted components

The two front ends share the quantized log energy cache, randomization schedule, language sampling mass (30/30/5/30/5 percent for ar/en/es/fr/zu) and original residual x-vector body. The log-mel front end retains the previous 0.9 per-band mean subtraction. PCEN uses a causal per-band smoother (0.05 update, initialized at the first frame), exponent 0.98, offset 2 and square-root compression. Augmentation mixes training-only noise clips, EQ and gain before normalization and applies masks and mixup afterward. A captured CUDA graph runs the optimizer after five eager steps, counting both toward exactly 20,000. AdamW uses 0.02 decay, 0.04 label smoothing and bfloat16 autocast.

For each non-CNN network the frozen clip representation is 768 pooled embedding features, 435 DSP features, 480 segment features and 5 language probabilities. The 128 overlapping segment means supply per-band mean, SD, range and 10th/50th/90th percentiles. The 467,340-parameter category MLP uses fold-training standardization and inverse category frequency sampling for 600 updates of 96 clips. Each saved classifier is reloaded to check held-out predictions. The per-network NPZ contains all clips to fit the corresponding category classifier. Only its own validation partition enters pooled scoring. Folder required/ contains only held-out output rows in prediction files.

## Results

The pipeline writes required/report.md, summary.csv, scores.csv, labels.csv, confusions.csv, runtime.csv and per-arm logits when the required runs finish. Stack weights and biases are safetensors. extended/ contains separate results if the optional 917,413-parameter CNN fits the remaining time. Its checkpoint is trained on log-mel with max pooling over time then mean pooling over mel. The CNN does not replace either required category model.

The per-class stack uses a softmax over model weights within each class and minimizes cross-entropy plus an L2 penalty on unconstrained scores. Calibration uses inner held-out logits within each outer training partition. Bias searches use three rounds of ±1, ±0.5 and ±0.25 and limit rare-label overprediction. Underlying networks use the original shared OOF bank throughout. Interpret this limitation alongside possible source overlap in the proxy groups.

For diagnostics, smoke.py runs temporary short GPU fits, check.py tests stacking and bias restrictions, and integration.py tests category replay and report generation with temporary synthetic arrays. Their logs are software checks only. No diagnostic metric is a competition result.
