# HNT — Open-set microplankton recognition
## Research-backed implementation priorities for the competition agents

**Goal:** Beat the reported 80%+ leaderboard result by at least 7 percentage points, while passing the organizers' offline verification. This is a target, not a prediction. No dataset images or actual experiment results were available when this document was written.

## 1. Understand the actual problem

- 4,800 labeled training images, 224 × 224, 14 classes (0–13).
- 3,000 test images; each specimen is known or belongs to an unseen taxon (label 14).
- No examples of the actual unknown class are available for training.
- This is **fine-grained open-set recognition (OSR)**, not ordinary 15-class classification and not generic image anomaly detection. Unknowns may look very similar to known organisms.
- Two independent skills are needed: identify which known class fits best, and decide whether the image fits any known class at all.
- Optimize **K**, macro F1 across known classes, and **U**, F1 for unknown. The pasted statement omits the formula combining K and U. Obtain the exact expression from the evaluation tab before optimizing. Until then report both metrics, their minimum and their harmonic mean as diagnostics only. Do not call any proxy the official score.

A classifier that predicts confidently on an unknown specimen can still be wrong. Rejecting every ambiguous image can also damage K. Unknown false positives are known-class false negatives, and missed unknowns are false positives for whichever known class is predicted.

## 2. Rules: hard constraints for every agent

- Random initialization; use ONLY provided training images and labels. Architecture and algorithm literature are fine; checkpoints, external datasets, external labels, APIs and teacher models are not.
- Never use test images for dataset statistics, discovery of taxa, representation learning, adaptation, clustering, pseudo-labels, threshold choice, nearest-neighbor galleries or batch normalization updates. Do not manually label test data.
- Prediction must be a function of exactly one image, frozen model state and fixed configuration. Predict in eval mode, independently of other IDs. Same-image deterministic augmentations appear compatible with this condition (confirm with organizers if ambiguous).
- Count **all** parameters and buffers, including BatchNorm running statistics, anchors, calibration state and every ensemble member. Leave margin under 5,000,000; aim for <=4.8M total. Quantization does not change parameter count.
- No embedding banks or data tables in the final bundle, even if calculated on training images. Prefer learned class-head weights or fixed analytic anchors. Small aggregate fitted calibration tensors should be declared as model state in safetensors, counted, and confirmed with mentors under the no-data-tables wording. A single scalar threshold is the simplest safe default.
- Do not copy any pretrained model, external normalization statistics, or dataset loaders from research repositories without auditing them. Use local packages and train-derived normalization.
- Do not reverse-engineer the dataset source to recover labels or match test images against external images. Do not use the leaderboard as a substitute for validation.
- Ordinary train-only label-preserving augmentation is integral to the plans below; ask mentors before adding synthetic 'unknown' classes, feature outlier synthesis, or extra generative models. None is needed for the core methods.

## 3. Best evidence: read in this order

### R1. Directly relevant research: Open-Set Plankton Recognition (Kareinen et al., 2025)
- Paper: https://arxiv.org/html/2503.11318v1
- Repository: https://github.com/Jookare/open-set-plankton-recognition
- Read sections 3.2–3.4 and 4.3 first. Look at the loss and distance score, and the threshold curves.
- Compared OpenMax, ArcFace and Class Anchor Clustering (CAC) on real phyto- and zooplankton images. CAC generally performed best; ArcFace also did well and was particularly strong on unknown phytoplankton with class-specific thresholds.
- They report promising open-set F-scores, but their own F-score definition is not our K/U combined metric. Also, their backbones were ImageNet-pretrained and they used larger datasets. **Neither those weights nor their data nor their published scores are transferable to this competition.**
- Adaptation: implement CAC on a small random-init CNN. Compare it directly to ArcFace and a CE classifier. Start with the analytic anchor matrix, not a gallery.

### R2. Same task, from-scratch evidence: Open-Set Plankton Recognition Using Similarity Learning (Mohamed et al., 2022)
- Paper: https://doi.org/10.1007/978-3-031-20713-6_13
- Full text: https://lutpub.lut.fi/bitstream/handle/10024/165047/badreldeen_bdawy_mohamed_et_al_open-set_plankton_post-print.pdf?isAllowed=n&sequence=3
- The authors used ArcFace and GeM pooling, with a randomly initialized ResNet-18, and held out whole species. Their mean unknown recognition was 65.20% versus 41.80% for their OpenMax comparator (Table 1). Their known-only accuracy was 94.60%. These are accuracy/recall results on their data, not our F1.
- ResNet-18 at standard width violates our cap. Their gallery-based matching also does not suit the no-data-tables requirement. Instead use a narrow residual net with a learned normalized class-head matrix and cosine rejection.
- Start with a simple cosine head, then add the ArcFace margin if useful. GeM is a cheap pooling alternative.

### R3. CAC original method (Miller et al., WACV 2021)
- Paper: https://arxiv.org/abs/2004.02434
- Full paper: https://openaccess.thecvf.com/content/WACV2021/papers/Miller_Class_Anchor_Clustering_A_Loss_for_Distance-Based_Open_Set_Recognition_WACV_2021_paper.pdf
- Code: https://github.com/dimitymiller/cac-openset
- This loss makes known-class outputs occupy compact, separated regions without requiring real unknown samples. It is an unusually good fit for our setting: essentially no extra network parameters, no gallery, cheap inference.
- Use the formulas in section 5 below. Do not import external checkpoints or benchmark datasets.

### R4. Strong simple OSR baseline (Vaze et al., ICLR 2022)
- Paper and code links: https://www.robots.ox.ac.uk/~vgg/research/osr/
- Source: https://github.com/sgvaze/osr_closed_set_all_you_need
- They found that better known-class classifiers often give better OSR, and a strong classifier with maximum raw logit can rival specialized methods.
- Practical use: do not train five separate classifiers just to compare confidence methods. Train one CE model and compare max softmax, max logit, energy, logit gap and distance using the same validation predictions.
- Use only the train-from-scratch concepts, not pretrained configurations.

### R5. Actual plankton competition winner: National Data Science Bowl 2015
- First-place team's detailed write-up: https://sander.ai/2015/03/17/plankton.html
- Code: https://github.com/benanne/kaggle-ndsb
- Useful insight: specimen orientation is often not important, and carefully chosen affine augmentations, CNNs and rotation-aware prediction helped. This was a closed-set competition, not our OSR task.
- Transfer only the image augmentation and architecture ideas. Do not reproduce their large ensembles, pseudo-labeling, or any training using unlabeled test images.
- Start with rotation and flips. Preserve morphology and aspect ratio; verify using **training images only**.

### R6. Cheap, complementary novelty scores
- Energy (Liu et al., NeurIPS 2020): https://arxiv.org/abs/2010.03759 ; code https://github.com/weitliu/energy_ood
- Mahalanobis (Lee et al., NeurIPS 2018): https://arxiv.org/abs/1807.03888
- Energy can be computed immediately from logits. Ignore energy-training recipes requiring external outliers or pretrained weights. Mahalanobis can capture distance from known-feature distributions; only use a compact train-fitted model state if mentors accept it, never a saved sample bank.
- Both are broader OOD literature, so semantic novelty in plankton may be harder than their benchmark settings.

### R7. Optional metric-learning variant: supervised contrastive learning (Khosla et al., 2020)
- Paper: https://arxiv.org/abs/2004.11362
- Same-class examples are encouraged to have similar embeddings and different classes separated. This could help if CE confuses visually similar taxa.
- Try CE + a small SupCon term using balanced batches/two views only if ArcFace/CAC are not sufficient. Keep the inference head compact. SupCon is not guaranteed to improve unknown detection.

### R8. Lower-priority open-set-specific loss: RPL/ARPL
- RPL: https://arxiv.org/abs/2011.00178
- ARPL: https://arxiv.org/abs/2103.00953
- Code: https://github.com/iCGY96/ARPL
- Train reciprocal class points to represent extra-class space. Potential alternative if the first three approaches plateau. Avoid adversarial confusing-sample generators unless the organizers explicitly approve their use and all applicable model constraints are met.
- Do NOT prioritize complex generative training over a validated baseline.

## 4. Validation is the first deliverable, not an afterthought

A normal random 80/20 split is necessary for known-class classification but cannot measure whether the model rejects genuinely novel classes.

Build two validation modes using only train/:

**A. Known validation**: stratified 80/20 or 85/15 split of all 14 classes. Deduplicate/group exact and near-identical training samples before splitting if necessary; preserve enough examples of each class. Use this to check closed-set macro F1, rare-class recall and calibration on the final model.

**B. Simulated unknown validation**:
1. Make 4 fixed folds holding out 3–4 complete classes in each fold, covering all 14 once.
2. In each fold randomly initialize the candidate model and train only on the remaining 10–11 known classes. Use an internal stratified train/known-validation split.
3. All withheld class images are pseudo-unknowns: label them 14 only for validation. They must never reach the network optimizer in that fold. Remap head indices consistently.
4. Use one portion of known validation for score calibration, another for scoring if sample count permits. For a rigorous final comparison, select thresholds/quantile policies across three simulated folds and evaluate on the fourth, rotating the scoring fold. Never choose the threshold and report it as unbiased on the same data.
5. Recompute K over the known classes active in that fold, not all fourteen (otherwise absent classes are incorrectly counted as zero).
6. Record K, U, known macro F1 before rejection, unknown precision/recall, known false-reject rate, OSCR/AUROC for diagnosis, confusion matrix and runtime. Record per-fold values, means and worst fold.
7. Exact unknown percentage in test is not provided. Test sensitivity by reweighting/resampling **validation** mixtures to hypothetical unknown fractions such as 10%, 25%, 40%, 50%; do not infer test prevalence. Prefer policies that remain good across these scenarios.

Use a single fixed fast screening fold at first if compute is limited; confirm finalists on remaining folds before claiming improvement. Make at least one hard split containing look-alike classes based on TRAIN-only visual similarity/confusion; report it separately.

**Threshold transfer:** raw logits from 10-class folds and 14-class models can differ. Transfer a calibrated policy such as the chosen known-score quantile, not the raw numeric value. Retrain on all 14 classes using a retained train-derived known calibration split, compute the actual threshold from that split, then freeze it. Do not refit on the calibration images afterward unless a properly independent new calibration set exists. Preserve class maps, normalization, calibration settings and seed in the reproducible pipeline.

## 5. Model experiments that deserve early GPU time

### Shared backbone and training

Use CNNs that preserve fine texture and shape. Two reasonable candidates:
- Narrow ResNet-18-style implementation, stem 3×3 stride 1 or 2; no aggressive initial max pool; stages e.g. [32,64,128,256], two residual blocks each, global pooling, 128-dimensional embedding/head if needed. Roughly 2.8M weights before exact count. This is not stock ResNet-18.
- MobileNetV3-Small initialized via `weights=None` with a 14-way head. Reference: https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html . Stock 1000-way model has around 2.54M trainable parameters; replacing its head reduces the count. Count buffers too. A lightweight architecture is useful for trying two complementary models under the total cap.

Use an actual parameter counter before training. For a possible two-backbone ensemble, choose widths up front to keep their total under the cap. Full-width ResNet-18, DenseNet-121 and EfficientNet-B0 with its standard head are not safe defaults.

Audit train images: class frequency, grayscale/RGB, foreground size, background distribution, padding, orientation, duplicate groups and sample resolution. No assumption that they are all grayscale. Preserve silhouette, thin appendages and texture. If native absolute specimen size is meaningful, do not erase it by tight cropping; compare raw frame to aspect-preserving preprocessing on validation.

Suggested starting recipe (hypotheses, not measured winners): 160 px for quick screening versus native 224 px for finalists; batch 32–64; AdamW lr 3e-4 to 1e-3, wd 1e-4 to 5e-4, 3–5 epoch warm-up then cosine decay, 40–60 epochs for full training subject to convergence and compute. Monitor validation; use mixed precision if available.
- Augment: rotation up to 360° if organism orientations are arbitrary, horizontal/vertical flips if morphology permits, small translations/scaling, mild brightness/contrast and optional mild noise. Use correct background padding and avoid cutting appendages.
- Avoid aggressive crop, blur, color jitter, CutMix or MixUp initially: they can erase taxonomic details or alter open-set logit geometry. Test any of these separately.
- If class counts are skewed, test class-balanced sampling OR modest inverse-sqrt class weights. Do not stack strong weighting and oversampling without evidence.
- Compare no label smoothing to mild smoothing only after the base classifier. Confidence scores depend on this choice.

### E0 — Cross-entropy CNN + rejection (mandatory baseline)

Train 14-way CE (fold has fewer outputs). For raw logits z and p=softmax(z), compare these **knownness** scores (higher = more known):
- MSP: max(p)
- MLS: max(z)
- Negative energy: T * logsumexp(z/T), with T=1 first
- Top-two raw logit gap
- Negative entropy: sum(p*log(p+eps))

Known class = argmax(z). Unknown if score < train-validation threshold.

Do a threshold sweep on simulated validation using the exact competition metric when available. Plot K vs U vs threshold. Try same-image TTA before adding another model: four deterministic quarter rotations, optionally flips; aggregate logits and compare aggregate score vs mean of individual scores. Measure knownness and calibrate using the same TTA policy used at inference.

Optionally compare geometric rejection using training-only class summary statistics with mentor approval: normalized feature cosine or diagonal/shrinkage Mahalanobis. Avoid a full high-dimensional covariance at this sample size. A cosine head is simpler and safer than a separately saved prototype table.

### E1 — CAC (top specialized method; start early)

For C known classes let z = network(x), shape [batch,C]. Anchor matrix A=10*I_C. For each class c calculate d_c=||z-A_c||_2.

Training:
```python
# y indexes the active known classes, not unknown
anchors = 10.0 * torch.eye(C, device=z.device)
d = torch.cdist(z.float(), anchors)
dy = d.gather(1, y[:, None]).squeeze(1)
loss = (torch.nn.functional.cross_entropy(-d, y, reduction="none")
        + 0.1 * dy).mean()
```

The CE term on negative distances is equivalent to the tuplet term. The second term pulls each point nearer its correct anchor. Initial alpha=10 and lambda=0.1 are grounded in R1; test lambda=0.05, 0.2 only if needed. Run FP32 distance calculations for stability.

Inference:
```python
d = torch.cdist(z.float(), anchors)
gamma = d * (1 - torch.softmax(-d, dim=1))
s, cls = gamma.min(dim=1)
pred = torch.where(s > threshold, 14, cls)
```

Here s is an **unknownness** score (higher = more unknown). Convert indices back to original labels. Also compare min(d) alone. Generate fixed anchors analytically (count their elements conservatively); fit only the rejection threshold from train-derived validation. The full published algorithm optionally updates anchor centers to class means; retain the analytic centers initially for a cleaner bundle and confirm permitted state if adding that step.

This is a full supervised solution with no actual unknown examples required. Optimize the rejection score, not the conventional classification accuracy alone.

### E2 — ArcFace cosine classifier + GeM pooling (other top specialized method)

- Normalize a 128-d embedding e and learn C normalized class weights W. Compute cosine_j=e·W_j.
- For a training sample's true class, replace cos(theta_y) by cos(theta_y + m), scale all logits by s, then apply CE. At inference remove the margin and use raw cosine similarities.
- Warm start with m=0 or ramp it in. Initial search s=16 or 30, m=0.15 or 0.25; tune rather than treating these as literature optima. ArcFace paper: https://arxiv.org/abs/1801.07698 .
- Known class is argmax cosine; unknown if maximum cosine is below a threshold. Do not apply a large softmax scale and then threshold saturated probabilities.
- Implement GeM pooling on non-negative final feature maps: (mean(max(x,eps)^p))^(1/p), try p=3 vs average pooling (p=1). Keep feature-map resolution adequate.
- This uses learned class weights instead of the published gallery. If classes are genuinely multimodal, consider a small learned multiprototype head (count everything), not a train-example embedding bank.
- Compare known/unknown scores and stability against CAC and E0; metric-learning variants may improve rejection for difficult look-alike taxa.

### E3 — Calibration and score fusion before more architecture search

Evaluate global thresholds and shared quantile policies by predicted class. For knownness scores, take lower-tail quantiles on known held-out predictions; for CAC unknownness, take upper-tail quantiles. Example quantile grid (knownness): 0.01, 0.025, 0.05, 0.10, 0.15, 0.20. Do NOT assume optimal quantile; tune with fold pseudo-unknowns. For rare classes shrink per-class thresholds toward global rather than fitting 14 separate knobs. Never use train optimization scores as if they were held-out scores.

If two different signals make complementary errors, standardize on known calibration statistics and combine e.g. MLS + cosine/distance. Fit only a small number of fusion weights (0, .25, .5, .75, 1) using simulated unknown folds. Do not use test-score percentiles, min/max or z-scoring. If mentor interprets learned calibration vectors as data tables, use a single global threshold or fixed simple head. Validate entire decision rule including accepted class.

### E4 — Ensemble only if the gain is measured

If CAC and CE/ArcFace have complementary errors, train two differently initialized small models (e.g. two narrow backbones totaling <=4.8M parameters AND buffers). Fuse train-calibrated knownness signals and calibrated known-class scores. Do not average CAC distances with raw CE logits directly. Recalibrate each candidate final decision rule. Ensemble only if repeated folds improve vs the best single model after counting every loaded tensor; otherwise use the single model. Same-model TTA is cheaper in parameter budget.

## 6. How to allocate time (~20 hours remaining as reported)

Adapt schedule to GPU throughput and number of available GPUs; don't launch every option at once.

| Window | Deliverable |
|---|---|
| 0–1 h | Verify exact score, rules, train audit, deterministic folds, baseline scorer and bundle skeleton; benchmark epoch duration. |
| 1–4 h | E0 CE and E1 CAC on screening fold; compare MLS/energy/MSP and CAC distance; create a valid early submission if possible. |
| 4–8 h | E2 ArcFace/GeM; tune only strongest augmentation and threshold policy; run additional validation folds for leading candidates. |
| 8–13 h | Full-resolution finalists, cross-fold comparison, TTA ablation, optional score fusion and budget-compliant ensemble if supported by data. |
| 13–16 h | Freeze winner recipe; train final 14-class model with calibration split. Repeat seed experiment where feasible. |
| 16–20 h | Offline train/predict smoke tests, parameter audit, shuffled/subset prediction checks, packaging, hashes and final submissions with buffer for failures. |

Parallel work, if resources permit:
- Validation/metric agent owns one shared set of data splits and reporting.
- Baseline agent owns CE + cheap rejection scores, and train/predict skeleton.
- OSR agent implements CAC and ArcFace against the same backbone and folds.
- Integration agent checks budget, calibration reproducibility and submission integrity.
- Don't let separate agents independently redesign splits and evaluation. This makes their numbers incomparable.

If resources are scarce, prioritize E0, E1 then E2. Do not add SSL, transformers, GANs, OpenMax or expensive hyperparameter grids unless the simple models have plateaued AND a specific validation error justifies it.

## 7. Experiment log and decision rules

Each run should output:
```text
run_id | seed | fold | resolution | architecture | state_size
loss | augmentations | train duration | checkpoint selection
known_f1_without_rejection | K | U | official_score_if_known
unknown_precision | unknown_recall | known_false_reject_rate | AUROC
threshold_type | quantile_or_threshold | TTA_policy | notes
```

- Store validation predictions in scratch only, for rapid threshold sweeps without retraining; never include them in the bundle.
- Revisit classifier if known macro F1 is weak before rejection; inspect per-class confusion and train augmentations.
- If known macro F1 is strong but U is low, focus on distance learning, rejection calibration and near-known errors. Do not simply train more epochs.
- If U precision is low: too many known samples rejected. If U recall is low: too many unknowns accepted. Tune threshold direction accordingly.
- Prefer a reproducible improvement across held-out classes, rather than a single lucky public leaderboard improvement. Reject candidates that only improve AUROC while F1 declines.
- Keep the best verified bundle before risky experiments. Do not promise a 0.87+ private score until evidence supports it.

## 8. Submission and verification checklist

Required structure (quoted paths follow the challenge):
```text
bundle.zip
  train.sh
  predict.sh
  weights/
    model.safetensors
  ...sources and requirements
```
- train.sh uses DATA_DIR=train data, OUT_DIR and SEED per organizers; no weights folder assumed, no external access. Must recreate all needed model state and threshold from scratch; no hardcoded data-derived artifacts in source.
- predict.sh uses DATA_DIR=test data, TEST_CSV, WEIGHTS_DIR, OUT_CSV. Loop over requested IDs, load one image, deterministic frozen inference, write original ID + integer label. Preserve label map. Ensure no test-dependent transforms, per-batch statistics or cross-image calibration.
- Parameter verification e.g. sum(p.numel() for p in model.parameters()) + sum(b.numel() for b in model.buffers()); include all independently loaded state, calibration scalars, anchors and ensemble components. Also sum serialized tensors and check extra runtime state separately. Do not count only requires_grad=True.
- Seed python, NumPy, PyTorch and dataloader workers. Fix split seed and config. Disable unstable operations where necessary; keep model.eval() and torch.inference_mode() for prediction. Use only locally installed packages.
- Run predict with full original, shuffled and half-size TEST_CSV using only the corresponding images. Compare each output by ID; values must be identical. Test absence of unrequested test images and verify no hidden assumptions about filenames/order.
- Re-run train.sh from scratch offline at least twice when possible, checking reproducibility of validation scores and output schema. The organizer will run it twice regardless.
- Verify CSV exactly: header id,label; 3,000 unique IDs for full test; integer 0..14; all IDs match test.csv; no index column. Subset runs should have exactly requested IDs.
- Zip code + actual weights, no raw data, cached tables, extra checkpoints or pickles. SHA-256 hash the final exact zip (e.g. sha256sum bundle.zip); include the hash in the matching Kaggle submission description. Keep immutable zip + CSV + checksum together.

## 9. Bottom line

Our strongest starting point is **a small random-init CNN with morphology-preserving augmentation and either CAC or ArcFace rejection**, benchmarked against CE + MLS/energy. The literature directly supports investigating these methods, not a guaranteed score. The competitive advantage is measuring true semantic novelty with whole-class holdouts, choosing a robust threshold that transfers to the real 14-class model, and ensuring reproducibility under the exceptionally strict inference rules.

Start with the two domain-specific papers R1/R2, then the CAC formula and CE baseline. The next thing to request from the organizers is the missing K/U scoring equation and clarification of TTA and compact calibration state; nothing else should block baseline implementation.
