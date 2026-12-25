# Competition freeze plan

Use the freeze to review evidence and prepare the next experiments. Plankton remains the primary challenge and runs directly on the laptop after the freeze permits training. The goal is first place with a five-percentage-point lead over the live leader. Noisy Tongues stays active as the second priority. Start its next round with existing artifacts and schedule GPU work around the Plankton runs. Confirm the organizer's freeze scope and remaining time before execution.

## Score targets

| Challenge | Best recorded public score | Leader in last supplied screenshot | Leader + 0.05 |
|---|---:|---:|---:|
| Plankton | 0.57712 | 0.63536 | 0.68536 |
| Noisy Tongues | 0.58999 | 0.77700 | 0.82700 |

These are planning targets from the last available standings. A public score is one sample of performance and gives no guarantee on the private leaderboard. Refresh standings when they become available. [Plankton experiment record](challenge-02-plankton/comparisons.md) · [Noisy Tongues experiment record](challenge-04-noisy-tongues/comparisons.md)

## Plankton gets the next GPU block

**Keep v1 as the control.** Balanced sampling scored 0.55970 publicly, CAC plus synthetic outlier exposure scored 0.57164, and width scored 0.55917. The cutoff sweep also failed to improve on 0.57712. These results reject those specific candidates. The sweep cannot tell us the prevalence of unknown species. On S6 validation, rare known classes were falsely rejected 19.5% of the time versus 11.9% for common classes. First separate known-class recognition errors from novelty ranking errors on the same splits.

| Order | Proposed comparison | Readout and decision |
|---|---|---|
| 1 | Run the staged v11 per-image median subtraction against v1. Keep training recipe, seed, splits, scorer and cutoff policy matched. Test v13 fixed crop separately. | Report known accuracy before rejection, rare and common known false rejects, unknown recall, mean and worst K×U. Review off-center crops for missing structures on training examples. Promote only after fresh species holdouts support the gain. |
| 2 | Compare v1's novelty scorer against a ViM-style residual score on the same saved features, if available. Fit the subspace and scales within each training split. | Freeze one scorer and cutoff on development splits. Confirm on fresh holdouts. Compare unknown recall at the same known acceptance rate. Count all stored statistics toward the 5M limit. |
| 3 | If v11/v13 improve the inputs, test whether they combine. If error analysis instead shows poor class separation, test one training-loss change that improves rare-class margins without full oversampling. | One matched change per run. Keep the existing checkpoint as fallback. Repeat a promising result on another seed if time permits. |

Vaze et al. motivate reporting closed-set accuracy alongside novelty detection and separating easy from hard unseen species. ViM combines classifier logits with the residual outside a principal feature subspace. Its published OOD results motivate a cheap held-out comparison. They do not establish a gain on unseen plankton species. [Vaze et al., Open-Set Recognition](https://www.robots.ox.ac.uk/~vgg/research/osr/) · [Wang et al., ViM](https://arxiv.org/abs/2203.10807)

The holdout script does not yet expose the bundle's crop and median-subtraction options. On release, connect the same preprocessing path and verify that default outputs match the current benchmark before fitting v11 or v13. Confirm the official score formula and averaging with the organizer's evaluation page. The project currently treats K×U as a local proxy. Fresh species pairs reuse species across the evaluation suite, so report them as a check against split selection bias.

**Make the first run diagnose a failure.** Report known-class accuracy before rejection, accepted-and-correct known rate, and unknown recall at matched known acceptance. Break out rare known species and harder unseen species pairs. Keep the same train-derived cutoff policy for the submission candidate. A fixed acceptance comparison is a diagnostic for ranking quality. It cannot establish which threshold will win on test. A recent plankton preprint shows that threshold conclusions can change with the evaluated species mix and metric. Use several train-derived holdout mixes and the contest metric. [Chen et al., community-aware plankton evaluation](https://arxiv.org/abs/2605.15835)

**Budget the laptop run before starting.** Verify whether v7, v11, or v13 already has complete artifacts and use them where their splits and recipes match. Start with the v11 median-subtraction comparison and preserve the full frame. Run the v13 crop separately if time allows. Check fit, evaluation, verification and packaging time before starting a second full run. Score the ViM comparison on CPU if the saved training and validation embeddings and logits are available. Confirm the stored projection and other fitted statistics fit the submission rules and 5M cap before promoting it.

## Noisy Tongues keeps S5 as the control

S6 is already packaged. Its three-way category blend improved grouped OOF category F1 from 0.5973 to 0.6160. The best rule emerged after inspecting several blends, and fold 4 drives about half the gain. The 48-row replay passed. The 707-clip half-set check remains pending in the record.

**Review S7 first once verification is allowed.** S7 adds training-prior logit adjustment to the S6 blend. The team record reports **0.6864** grouped OOF versus **0.6204** for S6, with **0.7042** on the same OOF data used to pick the final setting. Use 0.6864 as the recorded estimate, with the caveat that underlying base models are reused across calibration folds. The comparison was chosen after earlier experiments. Break out each head and the influence of the rare groups. The OOF gain includes three correctly predicted Zulu clips, while S6 and S7 predict the same five test IDs as Zulu. Check half-set parity on the exact S7 bundle and verify its offline rebuild status before selection. S5 remains the public baseline and S6 the paired ablation. [Menon et al., long-tail logit adjustment](https://research.google/pubs/long-tail-learning-via-logit-adjustment/) · [S7 experiment record](challenge-04-noisy-tongues/comparisons.md)

For one higher-risk follow-up, compare Track B attention pooling with linear-softmax pooling over crop-level category probabilities using matched crops, seeds and folds. Frequent clip-wide categories may need broader evidence, so include mean pooling as a control if it is cheap. Judge the candidate both alone and in a fixed S5-style blend. The cited paper compares pooling for weakly labeled sound events. Our topic labels can respond differently. [Wang et al., pooling comparison](https://arxiv.org/abs/1810.09050)

Hold the language model fixed for category comparisons. If time allows a separate language probe, compare mean pooling with a predeclared minimum number of agreeing high-confidence windows for Spanish and Zulu. Use leave-one-proxy-group-out on train and report correct clips plus false positives. Overlapping windows are correlated, and the few independent rare groups limit confidence. Park additional seed sweeps, severity-only corruptions and broad bias searches unless new validation evidence changes the case. Previous validation already rejected those changes or showed only marginal gains.

## Release evidence

- Select on train-only validation. Plankton uses matched standard and fresh species holdouts with a cutoff fitted without test scores. Noisy Tongues uses pooled grouped OOF and reports whether a few rare groups drive the gain.
- For each candidate, record the source revision or code hash, config, split hash, seed, exact command, runtime, and model plus fitted-state size. Use the same preprocessing and scoring paths for validation and inference.
- Apply the existing rules for offline training, eligible data, deterministic per-item inference and safetensors. Verify CSV IDs and labels, shuffled and half-set parity, parameter limits, and bundle SHA-256. Claude owns Plankton submissions per the shared handoff. Any automatic or manual submission remains subject to the user's authorization and the organizer's freeze.

## Approved order

> Historical order. For current compute priority, see [Challenge 4 agent instructions](challenge-04-noisy-tongues/AGENTS.md#current-priority).

On December 19, 2026, the user approved Plankton v11 on the laptop first, followed by Noisy Tongues S7 verification. Start when the freeze lifts.
