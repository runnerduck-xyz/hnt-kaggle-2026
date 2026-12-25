# Long-tail, few-shot and small-data training without pretraining (audio first, vision transfer)

Target setting for the notes: from-scratch audio classifier, under 5M params, 8 GB GPU, under 1 h of training, about 3k clips (about 25 h). Largest class has 1651 clips, smallest has 4–9 clips, and rare classes come from only 4–8 source videos. The metric is macro-F1. No pretrained weights or external data; self-supervision may use only the training audio.

Caveat for all vision numbers: most long-tail results are CIFAR-10/100-LT (ResNet-32, trained from scratch, 200 epochs) or ImageNet-LT/iNaturalist. Papers report top-1 accuracy or balanced error (1 − mean per-class recall), not macro-F1. Balanced accuracy rewards over-predicting rare classes more than macro-F1 does, because macro-F1 also penalises false positives into rare classes. Gains measured in balanced accuracy are therefore an upper bound on the macro-F1 gain.

## Loss and sampling: Balanced Softmax, logit adjustment, LDAM-DRW, CB loss, focal, decoupled training (cRT, τ-norm), sqrt sampling, and post-hoc bias tuning

### Takeaway
The cheapest large wins come from prior-aware logit corrections, either at train time (Balanced Softmax, or logit-adjusted loss with τ=1) or post hoc (subtract τ·log π_y with τ tuned on held-out data), plus tuned weight decay and a short class-balanced classifier re-train. Focal loss and effective-number class-balanced loss add little on their own in controlled re-runs. Do not stack Balanced Softmax with class-balanced sampling: it over-corrects.

### Cited Findings
- **Logit adjustment (Menon et al., ICLR 2021).**
  - Post-hoc rule: predict argmax_y [f_y(x) − τ·log π_y].
  - Loss version: add τ·log π_y to the logits inside softmax-CE, then predict the plain argmax.
  - The paper argues that applying the post-hoc correction on top of the logit-adjusted loss is "statistically incoherent" and likely harmful (double correction).
  - [Menon et al. 2007.07314](https://ar5iv.labs.arxiv.org/html/2007.07314)
- **Logit adjustment results, balanced error %, 5 trials, ResNet-32 on CIFAR and ResNet-50 on ImageNet-LT / iNat** ([Menon et al.](https://ar5iv.labs.arxiv.org/html/2007.07314)):

  | Method | CIFAR-10-LT | CIFAR-100-LT | ImageNet-LT | iNat |
  |---|---|---|---|---|
  | ERM | 27.16 | 61.64 | 53.11 | 38.66 |
  | Post-hoc LA, τ=1 | 22.60 | 58.24 | 49.66 | 33.98 |
  | Post-hoc LA, tuned τ* | 19.08 | 57.90 | 49.56 | 33.80 |
  | LA loss, τ=1 | 22.33 | 56.11 | 48.89 | 33.64 |
  | LDAM (no DRW) | 26.65 | 60.40 | 52.15 | 35.42 |
  | Weight normalisation, τ* | 21.50 | 58.76 | 49.37 | 34.10 |

  LDAM+DRW, from the text: 22.97 / 57.96 / – / 32.0.
- **Post-hoc τ is treated as a tuning parameter.** The authors motivate this by network miscalibration and choose τ on holdout data. Post-hoc LA at τ=1 already beats the best weight normalisation. [Menon et al.](https://ar5iv.labs.arxiv.org/html/2007.07314)
- **Balanced Softmax (Ren et al., NeurIPS 2020).** The loss is −log( n_y e^{η_y} / Σ_i n_i e^{η_i} ), which is the same as adding log-counts to the logits. [Ren et al. 2007.10740](https://ar5iv.labs.arxiv.org/html/2007.10740)
- **Balanced Softmax over-balances when combined with class-balanced sampling.** The effective weight becomes about 1/n² instead of 1/n. On CIFAR-100-LT at IF 200, BS+CBS+decoupled training scored 42.0 vs 45.1 for BS+decoupled training. Using n^{1/4} instead of n was worse. [Ren et al.](https://ar5iv.labs.arxiv.org/html/2007.10740)
- **Same-setup re-runs in Ren et al., top-1 % on CIFAR-100-LT at IF 200 / 100 / 10** ([Ren et al.](https://ar5iv.labs.arxiv.org/html/2007.10740)):

  | Method | IF 200 | IF 100 | IF 10 |
  |---|---|---|---|
  | CE | 41.0 | 45.3 | 61.9 |
  | Focal | 40.2 | 43.8 | 60.0 |
  | Class-Balanced loss | 39.9 | 44.6 | 59.8 |
  | LDAM (no DRW) | 41.3 | 46.1 | 62.1 |
  | cRT | 44.5 | 50.0 | 63.3 |
  | LWS | 45.3 | 50.5 | 63.4 |
  | BALMS (BS + meta-sampler) | 45.5 | 50.8 | 63.0 |

  Focal and CB loss were at or below CE in this controlled comparison.
- **LDAM-DRW (Cao et al., NeurIPS 2019).**
  - Margin: Δ_j = C / n_j^{1/4}, with C set so the largest margin is 0.5 on CIFAR.
  - DRW trains unweighted until the last LR decay, then re-weights. The paper describes inverse-frequency re-weighting.
  - On CIFAR-10-LT ratio 100 (error): ERM 29.64, LDAM 26.65, DRW alone 25.14, LDAM-DRW 22.97.
  - On step imbalance: ERM 36.70, LDAM 33.42, DRW 28.40.
  - On iNat: ERM 42.86, LDAM 35.42, ERM-DRW 36.27, LDAM-DRW 32.00.
  - DRW is the bigger contributor on small CIFAR and LDAM on iNat. Combining both was best throughout.
  - [Cao et al. 1906.07413](https://ar5iv.labs.arxiv.org/html/1906.07413)
- **Decoupling (Kang et al., ICLR 2020).**
  - Instance-balanced sampling learns the best representation.
  - Joint training ranks progressively-balanced 47.2 > square-root 46.8 > class-balanced 45.1 > instance 44.4 (ImageNet-LT, ResNeXt-50).
  - Decoupled classifiers, many / medium / few / all: joint baseline 65.9 / 37.5 / 7.7 / 44.4; cRT 61.8 / 46.2 / 27.4 / 49.6; τ-norm 59.1 / 46.9 / 30.7 / 49.4; LWS 60.2 / 47.2 / 30.3 / 49.9; NCM 56.6 / 45.3 / 28.1 / 47.3.
  - Fine-tuning the whole network instead of only the classifier was worse (46.3 / 48.8 vs 49.5).
  - τ can be chosen on the training set using mean per-class accuracy; this gave the same τ=0.7 as validation.
  - [Kang et al. 1910.09217](https://ar5iv.labs.arxiv.org/html/1910.09217)
- **Weight balancing (Alshammari et al., CVPR 2022), CIFAR-100-LT IF 100, ResNet-32, from the LT data alone.**
  - Naive CE 38.38. Properly tuned weight decay alone: 46.08 (+7.7).
  - A second stage that re-trains the classifier with class-balanced loss plus WD reaches 52.42; adding MaxNorm reaches 53.35.
  - Few-shot group accuracy went 11.43 → 12.17 (WD) → 32.63 (WD + CB + MaxNorm).
  - Comparison points: LDAM-DRW 42.04, LogitAdjust 42.01, τ-norm 47.73 (51.31 on the WD backbone), RIDE 4-expert 49.1.
  - The optimal weight decay is larger for smaller datasets. Fine-tuning the last 2 layers ≈ last layer; fine-tuning 5 layers is worse.
  - [Alshammari et al. 2203.14197](https://ar5iv.labs.arxiv.org/html/2203.14197)
- **Bag of tricks (Zhang et al., AAAI 2021).** Tricks can conflict. The best combination found was input mixup, then deferred re-sampling (DRS, with CAM-based balanced sampling), then fine-tuning after mixup training. [Zhang et al. AAAI 2021](https://ojs.aaai.org/index.php/AAAI/article/view/16458); [paper summary](https://astro.paperswithcode.com/paper/bag-of-tricks-for-long-tailed-visual)
- **Macro/threshold decisions for F1 (Lipton et al.).** For a calibrated classifier, the F1-optimal threshold is half the optimal F1. For an uninformative classifier, F1 is maximised by predicting everything positive. This shows how F1-tuned decision rules can push predictions toward rare classes. [Lipton et al. 1402.1892](https://arxiv.org/abs/1402.1892)

### Inferences
- **Recommended default for this setup:**
  - Train with plain CE or Balanced Softmax / LA-loss, with instance or square-root sampling. Never use BS together with class-balanced sampling.
  - Tune weight decay; expect a fairly large value given about 3k clips, per Alshammari.
  - Then tune a per-class logit bias of −τ·log π_y on group-aware out-of-fold (OOF) predictions to maximise macro-F1.
  - With an LA-trained model, check that the tuned τ comes out around 0. A clearly non-zero τ means calibration is off, which is fine to correct empirically on OOF data, but don't apply τ=1 blindly on top.
- **Post-hoc bias tuning vs loss-based adjustment.** In Menon's table, tuned post-hoc LA matches or beats τ=1 LA-loss on CIFAR-10-LT and ImageNet-LT and trails it on CIFAR-100-LT. Expect them to be within about 1–2 points of each other. Doing both (LA/BS loss plus a small OOF-tuned residual bias) is cheap and safe when the residual is tuned, not fixed at τ=1.
- **Macro-F1 specifics.** Balanced-error-optimal corrections (τ=1) likely over-predict 4–9-clip classes and hurt their precision. Expect macro-F1-optimal τ to be below 1 for the full prior correction, and tune it per model or ensemble.
  - Per-class bias vectors (C free parameters) overfit when a class has 4–9 OOF clips. Prefer a 1-parameter τ, or τ plus a few group-level offsets (head / mid / tail).
- **cRT / τ-norm / LWS as a 2–5 minute add-on.**
  - Freeze the backbone, re-train or re-scale the classifier with balanced sampling (cRT, LWS) or WD+MaxNorm, and evaluate on OOF.
  - Kang and Alshammari both show large few-shot gains (7.7 → 27–31 and 12 → 33 few-shot accuracy).
  - On top of an already logit-adjusted model the extra gain should be smaller; this is untested here.
- **Low priority:** focal loss and effective-number CB loss. In controlled re-runs they don't beat CE.
- **Moderate priority:** LDAM-DRW. It is good, but LA / BS reach similar numbers with fewer hyperparameters.

### Gaps
- No source reports these losses with macro-F1 as the metric, or on an audio long-tail dataset trained from scratch. All numbers are vision accuracy or balanced error.
- The LDAM paper's text says DRW uses inverse-frequency weights. I did not verify whether the released code uses effective-number weights.
- No direct published comparison of Balanced Softmax vs post-hoc τ-tuned LA in the same table was found.

## Augmentation for tiny audio data: SpecAugment, mixup / cutmix, speed and pitch, FilterAugment, EQ, noise mixing, feature-space aug, TTA — evidence on rare classes

### Takeaway
Mixup on log-mel is the best-evidenced single augmentation for small from-scratch audio training. In PANNs, mixup was the biggest gain on the 20k-clip subset, while balanced sampling alone did nothing there. Pitch shift is the safest waveform augmentation. FilterAugment (random band-wise gain) beats plain frequency masking on SED. Augmentation effects are class-dependent, so validate per class. Rebalanced mixup variants (Remix) target the minority side of the label.

### Cited Findings
- **PANNs (CNN14) ablations, AudioSet mAP** ([Kong et al. 1912.10211](https://ar5iv.labs.arxiv.org/html/1912.10211)):

  | Training set | No balancing, no mixup | Balancing, no mixup | Balancing + mixup |
  |---|---|---|---|
  | Balanced 20k subset | 0.224 | 0.221 | 0.278 |
  | Full 1.9M | 0.375 | 0.416 | 0.431 (log-mel) / 0.425 (waveform) |

  Mixup on log-mel beat mixup on waveform. SpecAugment was used, but no standalone ablation was reported.
- **Salamon & Bello 2016 (UrbanSound8K, 8,732 clips, 10 classes, 10-fold).**
  - SB-CNN accuracy was 0.73 without augmentation and 0.79 with time stretch, pitch shift, DRC and background-noise mixing (significant).
  - Pitch shift had the largest positive impact and hurt no class.
  - DRC and background noise hurt "air conditioner" (a continuous hum class).
  - Only half the classes did better with all augmentations than with a subset.
  - The authors propose class-conditional augmentation chosen on validation.
  - [Salamon & Bello 1608.04363](https://ar5iv.labs.arxiv.org/html/1608.04363)
- **Mixup on ESC.** It improved accuracy by 1.5 / 2.4 / 2.6 % (Mel features) on ESC-10 / ESC-50 / UrbanSound8K. Pitch shift and time stretch plus mixup reached 83.9 % on ESC-50 vs 80.7 % with mixup alone (GT features). [Zhang et al. 1808.08405](https://arxiv.org/pdf/1808.08405)
- **AclNet.** Mixup was "a big contributor" to 85.65 % on ESC-50 with an efficient CNN. [AclNet 1811.06669](https://ar5iv.labs.arxiv.org/html/1811.06669)
- **From-scratch ESC-50 can be weak.** One augmented CNN reported only 63 %, attributed to insufficient data. [Search summary of PMC10422379](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10422379/). This is a lower-quality source with a different protocol.
- **FilterAugment (Nam et al., KAIST).** It applies random gains to random frequency bands, a generalisation of frequency masking. On DCASE SED it gave +6.50 % PSDS vs +2.13 % for frequency masking, and was part of a 3rd-place DCASE 2021 Task 4 system. [Nam et al. 2110.03282](https://arxiv.org/abs/2110.03282v4)
- **Mixing augmentation types can conflict.** A later paper reports that mixing augmentation types can regularise inconsistently and often underperform each method alone. [2502.07208](https://arxiv.org/pdf/2502.07208)
- **Remix (rebalanced mixup).** Features are mixed as in mixup, but the label gives "disproportionately higher weight to the minority class". It is reported to beat Mixup, Manifold Mixup, CutMix and re-weighting / re-sampling on imbalanced CIFAR-10/100, CINIC-10 and iNat 2018. The abstract gives no numbers. [Chou et al. 2007.03943](https://arxiv.org/abs/2007.03943)
- **Mixup with re-sampling.** Bag of Tricks found mixup most effective when combined with deferred re-sampling, followed by a short fine-tune without mixup. [Zhang et al. AAAI 2021](https://ojs.aaai.org/index.php/AAAI/article/view/16458)
- **TTA can corrupt predictions.** Even with a net accuracy gain, TTA can flip many correct predictions to incorrect. Gains depend on data, architecture and augmentation policy. Learned (non-uniform) aggregation consistently beats a simple average. [Shanmugam et al. ICCV 2021](https://openaccess.thecvf.com/content/ICCV2021/html/Shanmugam_Better_Aggregation_in_Test-Time_Augmentation_ICCV_2021_paper.html); [arXiv 2011.11156](https://arxiv.org/abs/2011.11156)

### Inferences
- **Priority order for this setup:**
  1. Mixup on log-mel (or Remix-style minority-favouring labels), with a final few epochs without mixup.
  2. SpecAugment-style time / frequency masking, or better FilterAugment.
  3. Random crop or time shift within the clip.
  4. Small pitch shift (±1–2 semitones) and gain / EQ.
  5. Background-noise mixing using other training clips. Use with caution: it can mask stationary classes, per Salamon.
- **Rare classes come from 4–8 source videos.** Augmentation cannot create new acoustic environments. The main risk is learning video-specific channel or background cues. FilterAugment / EQ and cross-clip background mixing directly attack channel cues, so they are the most relevant for rare-class generalisation. This is an inference with no direct evidence.
- **Measure augmentation per class on group-aware OOF.** With 4–9 clips, a single clip flips a class's F1 by a lot. Use several seeds or folds before trusting a per-class conclusion.
- **TTA:** use only a few mild views (time shifts or crops), average log-probabilities, and verify on OOF that it improves macro-F1. Do not assume it helps.
- **Feature-space SMOTE / manifold mixup:** I found no audio evidence. Remix's abstract reports it beats Manifold Mixup on imbalanced CIFAR. Treat it as low priority.

### Gaps
- No standalone SpecAugment ablation from scratch on a small dataset was found.
- No per-class rare-class gains for mixup in audio were found.
- No speed-perturbation evidence for non-speech audio classification was retrieved.
- No audio-specific evidence was found for SMOTE or manifold mixup.

## Multiple-instance learning and pooling for clip labels (attention MIL, mean / max / LSE / softmax pooling, auto-pool) trained from scratch

### Takeaway
For clip-level tagging or classification, average-style pooling and its soft variants (linear or exp softmax, attention) beat max pooling. Max pooling gives gradient to only one frame and misses repeated events. No pooling function wins universally, so treat pooling as a cheap hyperparameter.

### Cited Findings
- **Wang, Li & Metze compared five pooling functions** (max, average, linear softmax, exp softmax, attention) under weak labels ([Wang et al. 1810.09050](https://ar5iv.labs.arxiv.org/html/1810.09050)):
  - Tagging F1 on DCASE 2017 was best with average pooling (50.0 and 53.8 in two experiments).
  - On AudioSet, exp softmax had the best mAP (0.362) and linear softmax the best d′ (2.575).
  - Linear softmax was best for localisation (error rate 84.7 / 78.9).
- **Gradient analysis from the same paper** ([Wang et al.](https://ar5iv.labs.arxiv.org/html/1810.09050)):
  - Max pooling gives gradient only to the top frame, which leads to false negatives.
  - Average pooling gives equal gradient everywhere and can boost false positives.
  - Attention pooling's weight gradients focus on low-probability frames in negative clips, leaving frame-level false positives unconstrained.

### Inferences
- For single-label multi-class clips with long durations (videos), use mean + max concatenation or attention pooling over time, then a linear head. Tune pooling with 1–2 quick runs.
- **Long variable-length clips:** at inference, aggregate window-level log-probabilities over the whole clip by mean, or by a tuned LSE / softmax temperature. This is MIL at inference and is cheap.
- **Rare classes with few source videos:** attention or LSE pooling may help when the class sound is brief within a long clip. This is unverified.

### Gaps
- Auto-pool (McFee et al., adaptive softmax temperature) was not retrieved. I have no numbers for it.
- No evidence was found on pooling choice under heavy class imbalance or with macro-F1.

## Ensembling and stacking: seed vs architecture diversity, log-prob vs prob averaging, snapshots, group-aware stacking, saturation

### Takeaway
Ensembling is one of the most reliable long-tail boosters. Multi-expert RIDE reports +5–7 % on long-tail benchmarks with gains on many, medium and few splits. Averaging logits / log-probs gives sharper (more confident) outputs than averaging probabilities, and some studies find it more accurate. Re-tune the post-hoc prior / bias after ensembling, because ensembling changes calibration.

### Cited Findings
- **RIDE.** Multiple experts with a distribution-aware diversity loss and a router beat the state of the art by 5–7 % on CIFAR-100-LT, ImageNet-LT and iNat 2018. It is the first method to raise many, medium and few splits at once, and it reduces variance across the class spectrum. [Wang et al. 2010.01809](https://arxiv.org/abs/2010.01809v3); [project page](https://people.eecs.berkeley.edu/~xdwang/projects/RIDE)
- **RIDE on CIFAR-100-LT IF 100.** The 4-expert model reaches 49.1, vs 53.35 for single-model WD + MaxNorm two-stage. Simple single-model tuning can match a long-tail ensemble method. [Alshammari et al.](https://ar5iv.labs.arxiv.org/html/2203.14197)
- **Logit vs probability averaging, calibration.** Averaging logits raises confidence; for under-confident MC-Dropout on CIFAR-10, ECE fell from 12.03 % to 5.44 %. It can hurt over-confident models. [CEUR Vol-3215 paper 19](https://ceur-ws.org/Vol-3215/19.pdf)
- **Logit vs probability averaging, accuracy.** In a heterogeneous deep-ensemble study, logit averaging consistently beat probability averaging. [arXiv 2607.05019](https://arxiv.org/pdf/2607.05019)
- **Generalized-mean aggregation (UAI 2026).** The arithmetic (r=1) and geometric (r=0) means are the reliable choices for log-likelihood. Rules outside [0, 1] gave inconsistent gains. [Razafindralambo et al. PMLR v337](https://proceedings.mlr.press/v337/razafindralambo26a.html)
- **MDCS (follow-up).** Argues that expert diversity drives long-tail ensemble gains; its few-shot table could not be cleanly extracted. [MDCS 2308.09922](https://arxiv.org/pdf/2308.09922)

### Inferences
- **Budget:** 1-hour training and a 5M-param cap per model. Assuming the cap applies per model, which needs checking against the challenge rules, a 3–5 member ensemble of small models is the most reliable extra +1–3 macro-F1. Diversity beats pure seeds: different input features (mel bins, hop), architectures (CNN vs CRNN), crop lengths and losses (BS vs LA vs CE + post-hoc).
- **Average log-softmax (geometric mean)**, then apply a single post-hoc τ·log π correction tuned on the ensemble's OOF.
- **Stacking or weight tuning must use group-aware cross-fitting.**
  - Folds should be split by source video, so rare-class OOF clips are not "seen" through sibling clips from the same video.
  - With 4–9 clips per rare class, keep stacking low-capacity: per-model scalar weights plus τ. A per-class meta-learner will overfit.
- **Saturation:** no source was found. Typical practice suggests diminishing returns after about 5 members. This is unsourced and listed as a gap.
- **Snapshot ensembles:** no source was retrieved. They are cheap (one training run) but less diverse than independent runs.

### Gaps
- No quantitative ensemble-size saturation curve for long-tail or small audio data was found.
- No source was found on snapshot ensembles under imbalance.
- No academic source was found on group-aware stacking specifically.
- Whether the 5M limit applies per model or to the total ensemble must be checked in the challenge rules.

## Prototype / metric-learning approaches (prototypical nets, nearest class mean, supervised contrastive) for rare classes without pretraining

### Takeaway
Nearest-class-mean on a backbone trained with standard CE is a strong, nearly free few-shot booster (Kang: few-shot 7.7 → 28.1). Supervised-contrastive auxiliary branches add about +1.6 points on top of logit compensation on CIFAR-100-LT, but need large batches and long schedules. Episodic prototypical training from scratch was weak as a DCASE few-shot bioacoustics baseline.

### Cited Findings
- **NCM** (class means of L2-normalised features, cosine nearest-mean) on an instance-balanced backbone, ImageNet-LT: many / medium / few / all = 56.6 / 45.3 / 28.1 / 47.3, vs joint CE 65.9 / 37.5 / 7.7 / 44.4. [Kang et al.](https://ar5iv.labs.arxiv.org/html/1910.09217)
- **Balanced Contrastive Learning (BCL)**, CIFAR-100-LT ResNet-32, end-to-end:
  - Accuracy 51.93 / 56.59 / 64.87 at IF 100 / 50 / 10, vs LDAM-DRW 42.04 / 46.62 / 58.71.
  - Ablation at IF 100, 400 epochs: logit compensation (Balanced Softmax) alone 50.8; plus a conventional SupCon branch 52.4.
  - Few-shot (<20 images) accuracy: 32.9 at 200 epochs, 35.5 at 400 epochs.
  - Batch size 256.
  - [Zhu et al. 2207.09052](https://ar5iv.labs.arxiv.org/html/2207.09052)
- **DCASE 2021 few-shot bioacoustic detection.** The prototypical-network baseline scored F-measure 20.1, vs 34.8 for template matching. [DCASE 2021 Task 5 results](https://dcase.community/challenge2021/task-few-shot-bioacoustic-event-detection-results)
- **DCASE 2022.** The prototypical baseline scored 29.59 on validation vs 68.74 for a segment-level metric-learning system. [Surrey 2207.10547](https://arxiv.org/pdf/2207.10547). That baseline may differ in setup from the 2021 one.

### Inferences
- **Cheapest experiment:** after training, compute L2-normalised class means of the penultimate features from training clips, using non-augmented crops. Then blend cosine-NCM scores with classifier logits (with a weight α tuned on OOF), or use NCM only for tail classes. Cost is minutes.
- **SupCon / BCL:** gains are about +1–2 points on CIFAR-scale data with 200–400 epochs and batch 256. Under a 1-hour, 8 GB budget with long audio crops, the return is uncertain. It is lower priority than the loss, sampling, mixup and ensembling items.
- **Episodic ProtoNet training:** do not replace standard CE training with it. The evidence suggests it is weaker than standard supervised training plus NCM or a re-trained classifier.

### Gaps
- No audio long-tail result from scratch compares NCM, SupCon and CE.
- Whether the DCASE prototypical baselines were trained from scratch was not confirmed.

## Self-supervised pretraining on the training audio only (BYOL-A, contrastive, masked modelling): worth it on about 3k clips / 25 h?

### Takeaway
In vision, SSL pretraining on the same imbalanced training set (no extra data) consistently helps, with the largest gains on tail classes and at higher imbalance. Gains were about 1–4 points of error on CIFAR-LT using cheap rotation prediction. For audio, there is no direct small-corpus evidence. Under a 1-hour total budget, in-domain SSL is a medium-cost, uncertain-gain option and should come after the cheaper items.

### Cited Findings
- **Yang & Xu (NeurIPS 2020), "Rethinking the value of labels".** SSL pretraining used only the imbalanced training set: rotation prediction on CIFAR-LT, MoCo on ImageNet-LT / iNat. Top-1 error, ResNet-32 ([Yang & Xu 2006.07529](https://ar5iv.labs.arxiv.org/html/2006.07529)):

  | Dataset, ρ | Method | Without SSP | With SSP |
  |---|---|---|---|
  | CIFAR-10-LT, ρ=100 | CB-CE | 27.63 | 23.47 |
  | CIFAR-10-LT, ρ=100 | LDAM-DRW | 22.97 | 22.17 |
  | CIFAR-100-LT, ρ=100 | CB-CE | 61.44 | 56.94 |
  | CIFAR-100-LT, ρ=100 | LDAM-DRW | 57.96 | 56.57 |
  | CIFAR-10-LT, ρ=50 | CE | 25.19 | 21.80 |

  - Gains grow with the imbalance ratio and are larger for tail classes.
  - Rotation beat Jigsaw, Selfie and MoCo on CIFAR. MoCo was best on larger data.
  - On iNat, cRT error went 34.8 → 31.9.
- **SSP helps weak baselines more than strong ones.** Gains are larger for weaker baselines (CB-CE about −4) than for strong ones (LDAM-DRW about −0.8 to −1.4). [Yang & Xu](https://ar5iv.labs.arxiv.org/html/2006.07529)
- **BYOL-A** learns from augmented views of a single segment: mixup with background from the same dataset plus random-resize-crop. The official code supports training on arbitrary audio files. [Niizumi et al. 2103.06695](https://arxiv.org/abs/2103.06695v2)
- **BYOL-A trained from scratch on different corpora (Ogg 2025/26).** Studies how pretraining-data domain affects transfer and splits long files into 10 s clips. I found no numbers for corpora as small as 25 h. [arXiv 2502.02366](https://arxiv.org/pdf/2502.02366)
- **VICReg on ESC-50 only.** VICReg was pretrained on ESC-50 alone (2k clips) with a mel ResNet-18 branch, to show applicability rather than state of the art. No from-scratch comparison numbers were retrieved. [Bardes et al. 2105.04906](https://arxiv.org/pdf/2105.04906)
- **SSAST pretrained on AudioSet** reached 82.2 % on ESC-50, with gains attributed partly to pretraining data scale. This underlines that big gains need big data. [SSAST 2110.09784](https://arxiv.org/pdf/2110.09784)

### Inferences
- About 25 h of audio is roughly 9,000 ten-second crops, comparable in count to CIFAR-LT training sets of about 10–20k images, where Yang & Xu saw gains. My estimate is that CIFAR-10-LT at ρ=100 has about 12k training images; this is from memory, not the fetched page.
- **Plausible upside:** a few macro-F1 points, mostly on tail classes. It is most valuable if the supervised baseline is still weak; it shrinks once LA / BS, WD and mixup are tuned.
- **Cost:** a separate SSL stage of perhaps 20–40 min on a 3070-class GPU for a small CNN. This is a guess and would eat about half the 1-hour budget.
- **If tried, use the simplest option:** BYOL-A-style augmentation-invariance, or a masked-spectrogram reconstruction pretext, on all training audio (it can use unlabeled portions of long clips), then fine-tune with LA / BS. Compare against an equal-compute supervised baseline. The question is whether SSL beats simply training longer.
- **Unlabeled test audio:** using it for SSL would be transductive. Check the rules; the user's memory note says per-image (here per-clip) test processing, which likely forbids it.

### Gaps
- No quantitative audio result was found for SSL pretraining on about 25 h of in-domain audio vs from-scratch supervised training with equal compute.
- No evidence on whether SSL gains survive after tuning WD, mixup and logit adjustment in audio.

## Overall ranking by expected macro-F1 gain per unit cost (synthesis for the target setup)

### Takeaway
Rank: (1) prior-aware logit correction with an OOF-tuned τ; (2) weight-decay tuning plus a short class-balanced classifier re-train; (3) log-mel mixup or Remix plus SpecAugment / FilterAugment; (4) a diverse small ensemble with log-prob averaging and a re-tuned τ; (5) NCM / prototype blending for tail classes; (6) pooling choice; (7) in-domain SSL; (8) SupCon / BCL. Focal loss and effective-number CB loss are not recommended as primary tools.

### Cited Findings
- **Largest cheap, single-model gains in controlled studies:**
  - Tuned weight decay: +7.7 on CIFAR-100-LT IF 100. [Alshammari et al.](https://ar5iv.labs.arxiv.org/html/2203.14197)
  - Class-balanced classifier re-training: +6.3 on top of that. [Alshammari et al.](https://ar5iv.labs.arxiv.org/html/2203.14197)
  - Logit adjustment: ERM 61.64 → 56.11 balanced error on CIFAR-100-LT. [Menon et al.](https://ar5iv.labs.arxiv.org/html/2007.07314)
  - cRT / τ-norm: few-shot 7.7 → 27–31 on ImageNet-LT. [Kang et al.](https://ar5iv.labs.arxiv.org/html/1910.09217)
- **Mixup** is the largest augmentation gain on the small AudioSet subset: mAP 0.221 → 0.278. [Kong et al.](https://ar5iv.labs.arxiv.org/html/1912.10211)
- **Focal and CB loss** are at or below CE in same-setup re-runs. [Ren et al.](https://ar5iv.labs.arxiv.org/html/2007.10740)
- **SSL on the training set** gives about 1–4 points of error reduction on CIFAR-LT, with tail-heavy gains. [Yang & Xu](https://ar5iv.labs.arxiv.org/html/2006.07529)
- **SupCon branch:** +1.6 over Balanced Softmax at 400 epochs. [Zhu et al.](https://ar5iv.labs.arxiv.org/html/2207.09052)

### Inferences
Suggested ranking table, as a qualitative synthesis. Gains are guesses translated from vision accuracy to macro-F1, not measured.

| Rank | Technique | Expected gain | Cost | Notes |
|---|---|---|---|---|
| 1 | Post-hoc τ·log π bias, τ tuned on group-aware OOF (or BS / LA loss + residual τ) | High | Minutes | Don't stack BS with balanced sampling; don't apply τ=1 on top of LA-loss |
| 2 | Tune weight decay; cRT / LWS / τ-norm or WD + MaxNorm classifier re-train | High (tail) | One extra short stage | Freeze backbone; re-train last 1–2 layers only |
| 3 | Mixup on log-mel (Remix labels optional) + time / freq masking or FilterAugment + small pitch / EQ | Medium–high | Free per step | Disable mixup for the last few epochs (Bag of Tricks); check per class |
| 4 | 3–5 member diverse ensemble, mean log-softmax, re-tune τ on ensemble OOF | Medium | Linear in members | Keep stacking low-capacity; group-aware folds |
| 5 | NCM / cosine-prototype blend for tail classes | Low–medium | Minutes | Free to test on OOF |
| 6 | Pooling (mean+max, attention, LSE) and clip-level window aggregation | Low–medium | Minutes | Avoid pure max pooling |
| 7 | In-domain SSL (BYOL-A / masked spectrogram / rotation-like) | Uncertain, low–medium | 20–40 min | Must beat an equal-compute supervised baseline |
| 8 | SupCon / BCL branch | Low (+1–2) | High (batch, epochs) | Probably not worth it under 1 h |
| — | Focal loss, effective-number CB loss, episodic ProtoNets | ≈0 or negative | — | Deprioritise |

- **Validation discipline is critical.** With rare classes drawn from 4–8 source videos, any random clip-level split leaks video identity and inflates rare-class F1. Every tuned quantity (τ, ensemble weights, augmentation choices) must be chosen on source-video-grouped OOF predictions. The noise floor should be measured across seeds: one clip of a 4-clip class is a 25 % recall swing for that class.

### Gaps
- None of the rankings has been validated on an audio dataset with macro-F1. Effect sizes are vision proxies and need confirmation on the project's own group-aware benchmark.
