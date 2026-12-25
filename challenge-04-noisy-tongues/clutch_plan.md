# Noisy Tongues clutch plan

The supplied standings show S4 in seventh place at **0.58134**. Sixth place is **0.70864**, and first is **0.75279**. The gaps are **12.730** and **17.145** percentage points. The scoreboard did not load through web research, so these are screenshot values. The deadline and remaining submission count need a live check before any upload.

## Handoff to Claude

Use this as the working plan for Challenge 4. Read [RULES_GUARD.md](RULES_GUARD.md), [AGENTS.md](AGENTS.md), and the S1–S4 history in [comparisons.md](comparisons.md). Preserve S4 and the original fold assignments as references. Check the live deadline, remaining attempts, and Track B v2 status before allocating compute. Keep a separate run record for any new candidate.

## What the scores support

- The language ensemble changed the public score from 0.50070 to 0.50460. Augmented DSP categories then raised it to 0.53999. Adding Track B to the category blend raised it to 0.58134. These are sequential public scores from the team record.
- The category blend scored 0.5928 on grouped out-of-fold predictions, versus 0.5454 for augmented DSP and 0.4862 for Track B alone. Preserve the blend as the control. The score gain is evidence that complementary category models matter.
- S4 public score does not expose the two component F1 scores. Its gap to local OOF cannot establish source overlap, or the absence of overlap.
- At the S4 OOF language F1 of about 0.627, matching 0.75279 locally would require category F1 near 0.837. That is a major improvement over 0.5928. The public leaderboard and pooled OOF are different samples, so this is a planning calculation.

## Confirmed defects and risks

1. **S4 cannot retrain through its normal entry point.** [train.sh](submission_02/bundle_stack_blend/train.sh) has a recipe in comments and prints a message. It produces no weights. Predictor parity on 48 rows does not verify offline retraining. Fix this before final selection. Derive any frozen split metadata solely from supplied training inputs or confirm with the organizer what metadata may ship. The staged recipe currently relies on a packaged fold CSV and repository paths.
2. **The inference path does extra work.** [assemble.py](submission_02/assemble.py) calculates clip category stack outputs, then replaces them with the augmented DSP and Track B blend. The published predictor also decodes audio in separate stages and leaves its temporary directory behind. Prove parity before pruning unused heads and passes or changing the bundle.
3. **Fold-ensemble deployment changes the comparison.** OOF uses one base fold model per held-out row. S4 averages five fold models at inference. Its language stack also weights raw logits per class, which makes the result sensitive to model-specific common logit shifts and scale. The OOF stack and bias also reuse base fits across calibration folds. Measure deployable fusion with train-only calibration. Never apply all five existing fold models to the training rows and report that as OOF.
4. **Rare-class coverage remains weak.** S4 predicts zero travel clips, two comedy clips, and one how-to clip. These counts do not prove errors because test support is hidden. Diagnose recall and precision on training folds only. A rare class may have only a few independent recordings. Class weighting cannot create independent evidence.
5. **Category models lose different information.** DSP drops absolute band means and summarizes the full clip. Track B applies near-complete band mean removal and learns from four ten-second crops per update, then pools all overlapping crops at inference. This can suppress useful spectral cues or favor brief background events. Separate these hypotheses with controlled tests.

## Proposed next round

1. **Verify S4.** Recompute its pooled OOF scores with the label-union metric. Check ordered IDs, feature parity, finite logits, and per-clip independence. Close the offline retraining gap and compare a rebuilt bundle with the saved reference. Record hashes and resource use.
2. **Finish the category experiment already underway.** Compare Track B v2 against v1 and the S4 blend on all five saved folds. V2 changes seed and augmentation together. Attribute gains only after a matched-seed comparison. Hold language predictions fixed. Compare category F1, common and rare label errors, predictions per class, and paired sensitivity to which proxy groups are included.
3. **Run one focused ablation if v2 offers no stable gain.** Test clip attention against mean-plus-max pooling under the same encoder and budget. Test a second, non-centered spectral view against the existing centered view if category errors suggest lost spectral cues. Preserve the S4 blend as control. Attention MIL provides a way to learn from clip labels while allowing different weights for different windows. [Ilse et al.](https://proceedings.mlr.press/v80/ilse18a.html)
4. **Test inexpensive fusion and imbalance changes.** Compare the current logit blend to equal probability pooling and train-only temperature scaling. Keep any tuning inside an outer grouped split and report how much the gain depends on individual rare groups. If sparse recall persists, compare inverse-frequency sampling with Balanced Softmax in a matched run. This paper addresses long-tailed visual recognition. Its result does not establish an audio gain. [Ren et al.](https://papers.neurips.cc/paper/2020/hash/2ba61cc3a8f44143e1f2f13b2b729ab3-Abstract.html)
5. **Keep corruption augmentation grounded.** FilterAugment supports varying frequency response as a robustness experiment. Existing smooth EQ has a related purpose. Ablate it separately from noise, crop and speed changes before spending GPU on more variants. The source measures sound event detection, which differs from topic classification. [Nam et al.](https://arxiv.org/abs/2110.03282)

Pooled grouped OOF weighted macro-F1 is primary. For the first category-only comparison, hold S4 language fixed and require a gain over S4 across pooled OOF, supported by error counts across multiple groups. Track fold means and per-class prediction counts. Accept a candidate bundle only after exact shuffled and half-set prediction invariance and a clean offline rebuild. Use only competition training audio and labels for fitting. Do not tune from test outputs or presumed test labels. Upload requires a separate user request.

## Decision gates

- First, check whether the existing v2 run has all five folds. Score existing outputs before rerunning anything. Record the S4 and v2 apples-to-apples results in comparisons.md.
- Prioritize the offline entry point and the paired category comparison. Time-box broader experiments against the actual time remaining. If a change helps only one rare proxy group, record the uncertainty and retain S4 as the reference.
- Before proposing an upload, report pooled weighted F1 and both component scores, per-class F1 and counts, offline rebuild status, CSV parity checks, bundle SHA-256, and verified submission budget. Keep the decision with the user.

## Shared Codex–Claude priority — 2026-12-18

> Historical plan. Follow the current priority and submission budget in [AGENTS.md](AGENTS.md#submission-budget-and-ranking-goal).

The user approved verification of the exact S7 bundle after the Plankton v11 laptop run. The order applies once the freeze lifts. See the [freeze plan](../freeze_plan.md#approved-order).

**Primary challenge: Challenge 2, Plankton.** Aim for first place with a five-percentage-point lead over the current leader. Give Plankton the next free GPU block. Raise the target as the leaderboard moves.

| Challenge | Team score | Leader | Leader + 0.05 target | Gain needed |
|---|---:|---:|---:|---:|
| Plankton | 0.57712 (#3) | 0.63536 | 0.68536 | 0.10824 |
| Noisy Tongues | 0.58999 (#10) | 0.77700 | 0.82700 | 0.23701 |

These standings come from the user's screenshots. The targets are goals. Verify live standings and the deadline before spending a submission.

- **Plankton:** Compare the current CAC + outlier exposure run with the 0.57712 baseline. Use fresh species holdouts and check false rejections on rare known species. Keep the baseline until a candidate clears validation and bundle checks.
- **Noisy Tongues:** Keep S5 as the control. Score the existing absolute-level Track B folds against S5 using 12-view DSP and fixed language predictions. At the handoff, the partial comparison was 0.62271 versus 0.62171 category macro-F1 on two folds. Wait for all five before drawing a conclusion. The watcher at trackb/compare_abs.py evaluates existing training outputs. Reserve new GPU time for Plankton first.
