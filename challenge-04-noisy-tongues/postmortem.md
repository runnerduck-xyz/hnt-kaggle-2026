# Post-mortem after S5 (2026-12-18, ~23:00)

Public: S5 0.58999 (7th). 6th place 0.70864, 1st 0.75279. All numbers below are pooled grouped OOF on training data unless marked public.

## 1. Where the score is lost

Score = 0.4 × language macro-F1 + 0.6 × category macro-F1, macro over the union of true and predicted labels.

Language (stack used in S2–S5), per class:

| language | train clips | proxy groups | precision | recall | F1 |
|---|---|---|---|---|---|
| ar | 1454 | 288 | .92 | .97 | .94 |
| en | 1064 | 165 | .92 | .93 | .93 |
| fr | 581 | 137 | .96 | .84 | .90 |
| es | 9 | 6 | 1.00 | .22 | .36 |
| zu | 5 | 4 | — | 0 | 0 |

Language macro-F1 is .627, but the three big languages average .92. The two rare languages carry 40% of the language score and are nearly unsolved. If es and zu each reached .8, language macro rises to about .88, worth about +0.10 total score. This is the largest single lever and roughly the size of the gap to 6th place. Earlier we concluded "language is not the bottleneck" because the 30-net stack barely moved it; that conclusion was about the big three only.

Category (S4-style blend), weakest classes: travel_events .29 (4 clips), nonprofits .36, howto .38, sports .46, news .49, comedy .50. Rare classes are under-predicted with high precision. Nested per-class bias did not help (.572 vs .593), so the models lack evidence, not calibration.

## 2. Hypotheses tested tonight and closed

- **Test is much more corrupted than train (domain shift).** Corrupting held-out training clips with the story effects collapses DSP language .61 to .35 and category .55 to .20. Our public score (.59) is close to clean OOF (.61), so the test set is not that damaged. Rejected as the main gap. Story-corruption augmentation also hurt OOF.
- **Train/test video overlap.** RULES_GUARD records test as 266 unseen videos, and clustering test clips is forbidden. Not a lever.
- **Calibration / rare-class bias.** Nested bias and probability pooling both lost.
- **More of the same.** Seeds and views give +0.005–0.01 each; the blend saturates.

## 3. What worked (evidence that transfers to public)

Augmented DSP (+.035 public), Track B as a second category view (+.041), 12 views + 3 seeds (+.009). Each gain was a new or better-regularised view of the category signal.

Tonight: Track B with an extra uncentered (absolute band level) view is weaker alone (.433/.412 vs .49) but adds as a third blend member: 12-view DSP + Track B v1 ×3 + absolute ×2 = .616 vs S5 .597 (4 of 5 folds up). Candidate S6.

## 4. Plan for 12 hours and 6 submissions

1. S6: add absolute-level Track B to the S5 blend (ready after test inference).
2. Rare-language attack (largest lever). Options, cheapest first:
   a. Crop-level language evidence: score every 4 s window and flag es/zu when several windows agree, instead of averaging logits over the clip.
   b. Dedicated one-vs-rest es and zu detectors trained on many short crops with heavy augmentation, evaluated leave-one-group-out (only 6 and 4 groups exist, so any estimate is very noisy).
   c. Accept that es/zu gains are mostly unverifiable locally; use at most one submission to test a rare-language change on public.
3. Category: more distinct views (e.g. different time scale or pooling), not more seeds.

Constraint reminders: no participant content (AGENTS.md), no test clustering or listening, every bundle must pass the half-set check and carry its SHA-256.
