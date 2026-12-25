# Plankton approaches

| ID | Candidate | Question | Eligible |
|---|---|---|---|
| P1 | Frozen DINOv2-B with entropy | How well does one backbone detect unknowns? | **No** — pretrained weights |
| P2 | Frozen DINOv2-S + B with entropy | Does combining features improve the mean without hurting difficult splits? | **No** — pretrained weights |
| P3 | ConvNeXt fine-tuned on known classes | Does adaptation improve unknown detection as well as known classification? | **No** — pretrained weights, 28M params |

Use src/openset_eval.py for P1 and P2 and src/finetune_eval.py for P3. Confirm pretrained weight eligibility first. Compare entropy with maximum softmax probability on the same splits to isolate the effect of the novelty score.

The official rules (see rules.md) forbid pretrained weights and cap the model at 5M parameters. P1–P3 stay as reference points only. The rows below are from-scratch candidates proposed by Claude Code; each is pending Codex review.

## From-scratch candidates (proposed by Claude Code)

All use `src/scratch_eval.py`: same 7 holdout pairs, seed 0, 75/25 known split, 25% unknown share, one global known-score quantile — matching `src/openset_eval.py`. Each candidate reports every eligible scorer (MSP, entropy, max logit, energy, NCM cosine, Mahalanobis, relative Mahalanobis); kNN scorers are reported as diagnostics only.

| ID | Candidate | Hypothesis | Baseline |
|---|---|---|---|
| S1 | Small ResNet (~2–3M params), class-weighted CE, dihedral + crop augmentation | A from-scratch CNN reaches high known accuracy; softmax-based scores give a usable unknown detector | P1 numbers as the pretrained reference |
| S2 | S1 trained with LogitNorm loss | Normalising logits during training stops over-confident logits and widens the known/unknown gap | S1 |
| S3 | S1 with a cosine (normalised) classifier head | Tighter angular class clusters help distance/NCM scorers | S1 |
| S4 | S1 + synthetic outlier exposure (cross-class CutMix/mosaic images pushed to uniform output) | Teaching the net that "mixed" organisms are unfamiliar improves U on truly unseen taxa | S1 |
| S6 | S1 at 192 px input, 80 epochs | S1/S2 show feature quality is the bottleneck (closed acc 85–87%, feature scorers > logit scorers); more pixels and longer training should raise K and separate unknowns better | S1 |
| S7 | S1 at full 224 px input, 80 epochs (Kaggle GPU) | If S6 helps, native resolution should help more; brackets the resolution effect | S1, S6 |
| S8 | 224 px + synthetic outliers (oe 0.5), 80 epochs | S7's early splits show 224 px lifts closed acc ~+5 pts and AUROC; S4's early split shows OE lifts acc too — test if they stack | S7 |
| S9 | 224 px CE, 150 epochs, EMA 0.999 | Good closed-set classifiers make good open-set detectors; longer training + weight averaging should raise both K and U | S7 |
| S10 | 224 px, Class Anchor Clustering loss (fixed anchors 10·I, λ 0.1), scores cac_gamma / cac_mind | inspiration.md R1/R3: CAC was best on real plankton open-set data; analytic anchors need no stored statistics, so a single scalar threshold suffices (safest under "no data tables") | S7 |
| S11 | 224 px, ArcFace head (s 16, m 0.2) + GeM pooling | inspiration.md R2: random-init ResNet-18 + ArcFace + GeM beat OpenMax on held-out plankton species (65% vs 42% unknown recognition) | S7 |
| S13 | 224 px, CAC loss + synthetic-outlier exposure 0.5 (outliers pushed to equal distance from all anchors) | S8 showed OE +0.032 at 224 px; Codex cx_cac128 showed CAC +0.034 over CE at 128 px. Test whether the two gains stack. OE cleared by mentor principle (rules.md) | S8, S10 |
| S5 | Ensemble of the best 2–3 configs, total ≤ 5M params | Averaging independent models stabilises the worst split | best single S-model |
| B1 | Blind Claude baseline (separate agent, sees only data/ and rules) | A frontier model working blind gives a score target to chase | submission #1 (0.577) |

B1 result (comparisons.md, 2026-12-19): validation K × U 0.278 on its own 3-class splits, 43.9% of test flagged unknown, 128 px / 50 epochs. Below our own model, so not useful as a target. **Dropped.**

Validation plan: pick the scorer and quantile per candidate on the 7 standard holdouts, then confirm the chosen quantile on fresh holdouts (different class pairs, seed 1) before recommending.

## Deadline decision, 19 December 2026

The team authorized one more submission if validation improved. We selected **S8 with M64** for that attempt. The classifier and training quantile remain unchanged. A third score accounts for how widely examples of each class spread around their center. It uses 14 fitted radii and one 201-point training score curve. The training data supply all statistics.

On seven matched 224 px seed-1 holdouts the mean K × U rose from 0.52445 to 0.53062 and the worst pair improved from 0.30379 to 0.34683. Four pairs improved. The alternative 10% class-specific rank blend scored 0.52340. See [the run record](comparisons.md#deadline-review-19-december-2026) for the rare-class tradeoff and the public results.

**Public outcome.** M64 scored 0.55939. The user then authorized one final direct attempt. The **v1 seed-1 replicate** scored **0.58129**, up from 0.57712 with seed 0. We recommend submission **60108670**. Both seeds use the same full-frame S8 recipe, relative Mahalanobis distance and entropy.
