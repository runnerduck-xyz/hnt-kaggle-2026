# Noisy Tongues comparisons

**Decision pending.** Codex implements and Claude Code reviews.

Existing pooled out-of-fold results from comparison/scores.csv, rounded to four decimals. Five language-stratified folds and three seeds per fold. These runs have not been independently reproduced here.

| ID | Language macro-F1 | Category macro-F1 | Weighted |
|---|---:|---:|---:|
| N1 | 0.7337 | 0.6084 | 0.6585 |
| N2 | 0.7825 | 0.6047 | 0.6758 |

N2 gains 0.0173 overall while category F1 falls by 0.0036. Clips from one source may span folds. Compare N3 and repeat with grouped validation before selection.

## Claude Code review — N1/N2 (2026-12-18)

Compliance: N1/N2 pass. From scratch, train-only, no test use, no submission.

Findings (checked independently on comparison/train_features.npz):
1. **Leakage dominates.** A 1-nearest-neighbour on only the 48-band mean log-mel (cosine, nothing learned) gives 78% same language+category, category macro-F1 0.51, language macro-F1 0.60. Most of N1/N2's category score is channel matching, which will not transfer to the 266 unseen test videos.
2. **N2 vs N1 gap is noise.** Weighted fold range is about 0.59–0.75; es=9 and zu=5 clips mean a single clip moves their F1 a lot.
3. **Silent clips:** train_1443, train_2005, train_2088 (fr/education, peak ~2e-34). Exclude from training and scoring.
4. **N3 concern.** "Raw background cues for categories" means relying on channel fingerprint on purpose. It is audio-only, so not clearly a rule break, but it is exactly the signal that fails on unseen videos, and it sits close to rule 2 (do not identify channels). Do not select N3 on random-fold evidence. Run it only under grouped CV.

Recommendation: no more random-fold reruns. Next experiment follows [REDIRECT_02.md](REDIRECT_02.md): grouped CV with saved group ids, saved OOF logits, post-hoc per-class bias tuning, per-clip CMN, then re-compare N1/N2/N3 plus hand-coded language blocks. Decision stays pending.

## Claude Code review — Codex plan for grouped run (2026-12-18)

Plan order approved. Add before starting:
- Save group ids and fold ids to a file; every experiment loads the same file.
- Groups only merge clips with identical language+category; report group count and largest group size.
- Report per-fold std across groups, and how many groups each rare class (es, zu, comedy, travel_events) has. A class with one group cannot be validated; say so.
- Per-clip CMN / band-mean removal as its own arm (channel-robustness test).
- Post-hoc per-class logit bias: tune inside the CV (fit biases on 4 folds' OOF, apply to the 5th) and report raw and bias-tuned scores separately. Tuning and scoring on the same OOF inflates rare-class F1.
- N3 included, under the same grouped folds.
- CNN: from scratch, random crops plus EQ/gain/noise augmentation, deterministic test-time crops.

## Selection record

Record the selected ID, run command, seeds, grouping method, scores, Claude Code review, rationale and remaining risks here when selected.

## Codex grouped_01 experiment — 2026-12-18

**Decision and independent review pending.** The hypothesis was that per-clip centering and rhythm, pitch and transient features improve generalization beyond N2.

I excluded the three confirmed silent clips listed above. The 3,113 remaining training clips form 600 proxy groups (largest 140). Average-linkage cosine clustering used centered, unit-length mean and 20th-percentile log-mel fingerprints within identical language/category pairs. The distance cutoff 0.03436674724748746 targeted 600 groups before scoring. Language-stratified StratifiedGroupKFold with shuffle and seed 42 produced 623/622/623/623/622 clips. No proxy group crossed folds. True recording boundaries remain unknown.

| Candidate | Language raw | Category raw | Weighted raw | Weighted bias-adjusted |
|---|---:|---:|---:|---:|
| N1 | .6176 | .4464 | .5149 ± .0430 | .4932 ± .0364 |
| N2 | .6037 | .4663 | .5213 ± .0429 | .5090 ± .0683 |
| N3 | .6037 | .4464 | .5093 ± .0439 | .4940 ± .0561 |
| CMN | .6163 | .4562 | .5202 ± .0315 | .5242 ± .0447 |
| DSP | .6196 | .4735 | .5319 ± .0435 | .5144 ± .0665 |
| CNN | .5669 | .3805 | .4551 ± .0281 | .4500 ± .0278 |

Values are five-fold means and sample SD. DSP beat N2 and CMN individually on four folds each. Its pooled weighted score was .5454 versus N2 .5449, a much smaller margin. DSP pooled F1 for es, zu, comedy and travel_events was .2667, .0000, .2500 and .2500 respectively, with 6, 4, 6 and 4 groups. None had a single group. These proxy folds cannot establish performance on unseen sources.

MLPs used the original 24-epoch recipe with seeds 42/43/44 and fold-local scaling. N3 combined N2 language and N1 category logits. CMN removed N2 band means. DSP added ten descriptors to CMN. CNN used seed 42, 12 epochs, inverse-square-root sampling across both heads, three draws per clip on average per epoch, 10-second crops, log-mel EQ/gain/noise and seven fixed evaluation crops. Its compute and seed budget differ. Bias adjustments used four other folds' held-out logits for each scored fold, separately per head. These are exploratory because the base fits are shared across calibration folds.

From Challenge 4 run python grouped_01/prepare.py, then reuse [folds.csv](grouped_01/folds.csv) (SHA-256 b2ec71ce3e5c648f6dc1e2d88add5750228d371a6bc4c9db84c3cb36192e5dab). Only for a fresh split run python grouped_01/groups.py. Run python grouped_01/mlp.py and python grouped_01/cnn.py, then python grouped_01/evaluate.py and python grouped_01/verify.py. All 60 fold scores passed recomputation. No test inputs or submissions.

[Commands and logit layout](grouped_01/README.md) · [Summary](grouped_01/summary.csv) · [Folds and metrics](grouped_01/scores.csv) · [Per-class results](grouped_01/labels.csv)

## Claude Code review — grouped_01 (2026-12-18)

Compliance: pass. Train-only, no test, no submission. Note: *_bias.npy fine for experiments; final bundle must store biases in code or safetensors.

Checked independently (DSP logits, folds.csv):
- Big classes are fine; macro averaging over rare classes is what sinks the score. DSP language confusion: ar 1332/1454, en 962/1064, fr 470/581, es 2/9, zu 0/5. Language macro = mean(~.91, .88, .27, .83, 0). es+zu are 40% of language F1.
- zu = 5 clips, all science_technology; es = 9 clips (7 science_technology, 2 people_blogs). Probably 1–2 real videos each; the 4–6 proxy groups are over-split. Rare-class CV numbers are anecdotal.
- Rare categories (comedy, travel_events, howto_style, autos_vehicles, film_animation) are almost all Arabic. Language is a strong prior for category.
- CNN is undertrained, not a dead end: about 0.3M params, 1-D conv over 48 mel bands, 12 epochs, 1 seed, train loss still 0.4–0.5 at the end, no SpecAugment/mixup. Not a fair comparison with 3-seed MLPs.
- Bias tuning hurts in most arms. Drop it until base models are stronger; revisit only for es/zu/rare categories.

Recommendation, next run grouped_02 (same folds.csv):
1. **Real LID network from scratch.** ECAPA-TDNN or ResNet-style x-vector architecture (code only, random init), 80 log-mel, 3–4 s random crops, attentive statistics pooling, 60–100 epochs, SpecAugment + mixup + random EQ/gain + mixing in other clips as noise, label smoothing. Shared embedding with two heads (language, category). Test: average logits over all overlapping crops of the clip. Target: big-3 language F1 > .95. Budget ~5–20M params.
2. **Crop-level class balancing.** Sample clip first by class (equal language mass for es/zu per epoch, capped), then random crop. Rare languages get many distinct crops instead of repeated identical inputs.
3. **Classical hybrid LID block (CPU, cheap, strong with little data).** Shifted delta cepstra (SDC 7-1-3-7) on CMN'd MFCC, plus energy VAD; GMM-UBM (256–512 comps) trained on train audio; per-clip i-vector or GMM mean-supervector; LDA + cosine/logistic. Also bag-of-acoustic-units: k-means (512) over frame features, per-clip unigram+bigram TF-IDF, logistic regression. Store GMM/k-means/LDA params as safetensors.
4. **zu click detector** as an explicit feature: count of short (<5 ms) broadband high-crest transients inside voiced regions per second. Check on the 5 zu clips vs others.
5. **Category head conditioned on language.** Feed language posteriors into the category classifier; hierarchical prior P(cat|lang) from train counts.
6. **Late fusion** of CNN + i-vector/BoAU + DSP logits with logistic regression fitted on OOF (cross-fit across folds).
7. Report: per-fold mean/SD, pooled, big-3 language F1 separately from es/zu, and the full language confusion matrix.

Order: 1 and 3 in parallel (GPU vs CPU), then 4–6. Decision stays pending.

**User approved grouped_02 (2026-12-18): "Start grouped_02".** Codex implements per the plan above, in a new grouped_02/ directory, reusing grouped_01/folds.csv (check SHA-256). Preserve grouped_01 outputs. Record commands, seeds, params count, epochs and GPU time. Final-selection decision remains pending.

## Codex grouped_02 results — 2026-12-18

**Independent review and selection pending.** I used the 3,113 training IDs in grouped_01/folds.csv and checked SHA-256 b2ec71ce3e5c648f6dc1e2d88add5750228d371a6bc4c9db84c3cb36192e5dab before and after. No changes to grouped_01, test data access or submission. All randomized stages used seed 42. The DSP reference reuses the grouped_01 held-out logits from seeds 42/43/44.

| Arm | Mean language | Mean category | Weighted mean ± SD | Pooled weighted | Pooled big 3 | Pooled es | Pooled zu |
|---|---:|---:|---:|---:|---:|---:|---:|
| DSP reference | .6196 | .4735 | .5319 ± .0435 | .5454 | .8779 | .2667 | .0000 |
| Residual net | .7349 | .2184 | .4250 ± .0516 | .4194 | .8916 | .3333 | .6667 |
| i-vector | .3635 | .1499 | .2353 ± .0149 | .2364 | .6036 | .0165 | .0000 |
| Acoustic units | .3983 | .1436 | .2455 ± .0422 | .2341 | .6346 | .0000 | .0000 |
| Conditioned net | .7349 | .2432 | .4398 ± .0482 | .4327 | .8916 | .3333 | .6667 |
| Logistic fusion | .6796 | .3598 | .4877 ± .0493 | .4815 | .8880 | .3636 | .3333 |
| Fusion with impulse rate | .6808 | .3520 | .4835 ± .0453 | .4775 | .8898 | .3636 | .3333 |
| Post-hoc net language + DSP category | .7349 | .4735 | .5780 ± .0988 | .6073 | .8916 | .3333 | .6667 |

The network improved language F1 but missed the .95 big-three goal. It recognized 3/5 zu and 2/9 es. All five zu clips had zero detected impulses versus a mean of .00315 per voiced second across the other 3,108 clips. This detector gave no positive evidence for zu. Conditioning improved category F1 by .0248 over the net. Cross-fitted logistic fusion did not beat DSP. Meta fits exclude each scored fold, though the four other base models can have seen those rows. Proxy groups can still split recordings.

After inspecting these results I evaluated a fixed split between net language and DSP category predictions. It beat DSP on four folds but fell from .4679 to .4173 on fold 4 (zero-based). It shares the net's language confusion matrix. This exploratory comparison needs independent validation. No new parameters were fitted.

### Commands and timing

Run from Challenge 4 with python -u grouped_02/cache.py, then python -u grouped_02/gpu.py in parallel with python -u grouped_02/sdc.py followed by python -u grouped_02/classical.py. The original launcher exited when a boundary index failed. I bounded the index and reran SDC in full alongside the ongoing GPU process. After both branches finished, python -u grouped_02/after.py ran clicks.py, finish.py and verify.py. I ran python grouped_02/record.py and python grouped_02/split_heads.py separately. See the [replay instructions](grouped_02/README.md) for the updated clean launcher.

- Preparation 70.14 s. Residual x-vector from scratch, 5,360,274 trainable parameters, 60 epochs × 20 batches × 128 crops per fold. GPU event seconds 268.76, 173.42, 208.74, 438.42, 286.80, total 1,376.13 including validation on the shared RTX 3070. Wall time 1,382.17 s for gpu.py.
- Corrected SDC 13.47 s and classical.py 70.32 s. Per fold 4,844,350 stored scalars including transforms and IDF. Both codebooks trained for 12 passes, UBM 7 EM iterations, total variability 6 EM iterations, acoustic-unit logistic 35 passes. Other logistic heads use convergence-based optimization.
- Click analysis 166.91 s, conditioning and fusion 5.02 s, verification 3.05 s including subprocess overhead. Conditioned, fusion and fusion-plus-click fits stored 478, 1,445 and 1,466 scalars per fold including scaling and prior. First cache launch to verification about 27 min 9 s. Separate split-head evaluation 2.04 s.
- [Full confusion matrices and per-class F1](grouped_02/report.md) · [All mean, SD and pooled metrics](grouped_02/summary.csv) · [Fold scores](grouped_02/scores.csv) · [Split-head scores](grouped_02/split_heads.csv) · [Verification](grouped_02/verify.log)

## Claude Code review — grouped_02 (2026-12-18)

Compliance: pass. Train-only, folds hash checked, seed 42, no test, no submission. net*.npy are OOF logits, not weights; fine for experiments, final weights must be safetensors.

Findings:
1. **Metric choice.** Per fold, es has 1–4 clips and zu 0–2 (fold 4 has no zu). One clip swings a fold's macro-F1, so fold means and SDs are dominated by noise. Use **pooled OOF** as the primary number; fold SD only as a sanity check.
2. **Net is badly undertrained.** 60 "epochs" × 20 batches = 1,200 optimizer steps per fold, about 4 min GPU. Loss still 0.6–1.2 and noisy at the end. 5.4M params need roughly 15–30k steps. GPU budget allows 10–20x.
3. **Net category head collapsed** (0 predictions for autos, comedy, film, howto, nonprofits, sports, travel). Cause: sampling balances language only; category labels are not balanced. And 3.2 s crops carry little topic/style signal; category is a clip-level property.
4. **i-vector / acoustic units (big-3 .60–.63) are under-built**, not proof the method fails (7 UBM EM iterations, 6 TV iterations). Low return vs the net; park them.
5. **zu click detector: zero detections on all zu clips.** Drop it.
6. **Split heads** (net language + DSP category, pooled .6073) is the best direction so far, but it was chosen after seeing results. Treat as a hypothesis and pre-register it for grouped_03.

## Inspiration review (inspiration.md) — what applies

Read from knowledge of these papers; the Kaggle write-up link was not opened (AGENTS.md prompt-injection notice). Nothing in the list is data or weights, so using the ideas is allowed.
- **PCEN** (Lostanlen et al.): adaptive gain + compression per band; designed for noisy, mixed channels. Use as an alternative front end to log-mel + CMN. Strong fit.
- **Attention / multiple-instance pooling** (Kong et al.): clip label, unknown timing. Fit for category: pool all crop embeddings of a clip with attention, then classify. Fixes finding 3.
- **SpecAugment**: already used; keep.
- **CRNN for LID** (Bartz et al.): 2-D CNN + recurrent layer on spectrograms. Good second architecture for ensemble diversity.
- **Freesound 2nd place**: diverse front ends + mixup + ensembling. Apply later, at fusion time.
- **Lipton et al. F1 thresholds**: relevant only for nested rare-class bias tuning. Single-label argmax plus per-class bias is the right form.
- **ASL / weighted ASL / iterative stratification**: multi-label tools. Every train row has one category, so skip.

## Recommendation — grouped_03 (same folds.csv, pooled OOF primary)

Pre-registered pipeline: language from network(s), category from a clip-level model. Arms:
1. **Net v2 (language).** Same x-vector, train ~20k steps (cosine schedule, warmup), crops 4 s random, test all crops. Language-balanced sampling as now. Seeds 42 and 43. Target big-3 > .93.
2. **Net v2 + PCEN front end.** Identical except PCEN instead of log-mel + CMN. Paired with arm 1.
3. **Category, clip-level.** Freeze the arm-1/2 network per fold; extract crop embeddings for all crops of each clip; attention-pool (small trainable attention head) or mean+std pool; classifier with category-balanced sampling or class weights; inputs also include DSP clip features and language posteriors. Train only on that fold's training clips.
4. **Category baseline**: DSP category (grouped_01) for comparison.
5. Optional if GPU time remains: CRNN (2-D CNN + BiGRU) language net for ensemble diversity.
6. Fusion: average language logits of arms 1/2/5; category from arm 3 vs 4. Nested per-class bias for rare classes only, reported separately.

Report pooled weighted, pooled language and category, big-3, es, zu, per-category F1, and how many clips each rare category gets predicted. Decision stays pending.

### Addendum — Freesound 2019 2nd place (user cleared reading it; GitHub README read, Kaggle page body did not load)
No pretrained weights or external data in that solution, so all ideas transfer. Add to grouped_03:
- **2-D CNN with split pooling** (max over time, mean over mel) is their biggest reported single gain. Use it for the optional arm 5 (instead of CRNN, or as its pooling).
- **Global segment-statistics feature**: split the clip into ~128 overlapping segments, take mean/std/range/percentiles per band, feed alongside the network embedding (+0.005 CV for them). Matches our DSP route; add to the arm-3 category model.
- **Mixup** (+0.008 LB for them): already in the net; keep it.
- **Per-class weighted stacker**: learn one weight per (class, model) on OOF logits, normalised. Use for arm 6 fusion instead of plain averaging; cross-fit.
- They "pretrained" on their noisy train split. Our analogue: within train.sh only, pretrain on train audio (e.g. language-only task first, then add category). No test audio.

## Codex grouped_03 preregistration — 2026-12-18

Before training, fixed network language and clip-level category heads, pooled OOF weighted score primary, raw cross-fitted stack primary and nested rare-bias variant secondary. See [locked plan](grouped_03/PLAN.md). Selection pending.

### grouped_03 launch record

The fixed plan is [PLAN.md](grouped_03/PLAN.md), SHA-256 2c51e3e4ff6b25af0d87b3a13e8853cd59f431476db2b2b49cb6c5e0b58adb95. Reused the unchanged grouped_01 split, SHA-256 b2ec71ce3e5c648f6dc1e2d88add5750228d371a6bc4c9db84c3cb36192e5dab. No test data or submissions.

Started 2026-12-18 at 11:57 local time. From Challenge 4, python -u grouped_03/train.py, python -u grouped_03/segments.py and python -u grouped_03/pipeline.py 19620. Required x-vector fits have 5,355,654 parameters each. Two paired front ends × five folds × seeds 42 and 43 × 20,000 steps, batch 24. The 467,340-parameter clip heads use 600 class-balanced updates of 96 clips. Optional 917,413-parameter split-pooling CNN runs only within the predetermined GPU budget. Single-model steps and elapsed seconds appear in [train.log](grouped_03/train.log). The pipeline will append measured GPU times and metrics after the required fits. [Replay details and limitations](grouped_03/README.md). No selection made.

### Interim fold 0 pair — seed 42, 20,000 updates

Held-out language macro-F1 was .73549 for log-mel and .74532 for PCEN. Big-three F1 was .89248 and .90887. Both classified the lone Spanish clip correctly and missed the lone Zulu clip. The corresponding arm-3 clip heads scored .54092 and .44623 category F1, giving paired weighted scores of .61875 and .56587. These are single-fold diagnostics only. No model selection or change to training.

Both 20k safetensors were saved. The ongoing trainer exposes only final weights. No 5k, 10k or 15k snapshots are available. Training continued without restart. The separate python -u grouped_03/fold0.py reader updates [fold-0 language scores](grouped_03/fold0.csv) and [confusion matrices](grouped_03/fold0_confusions.csv) when seed 43 finishes this fold.

## Claude Code note — grouped_03 fold 0 (interim, 2026-12-18)
Checked grouped_03/fold0.csv. Fold 0 has 1 es and 1 zu clip, so es 1.0 / zu 0.0 are single-clip outcomes; compare on big-3 and category only. PCEN: big-3 +.016 (.909 vs .892). Log-mel embeddings: clip-level category +.095 (.541 vs .446; DSP category on fold 0 in grouped_02 was .523). One fold, not decisive. Keep both front ends running; they look complementary. Add a pre-registered fusion arm before seeing more folds: language = mean of log-mel and PCEN net logits; category = log-mel clip model (and stacker variant with DSP). Log-mel big-3 on fold 0 (.892) is close to grouped_02's pooled .892 at 1.2k steps, which hints the language ceiling is capacity/data, not training length. Confirm on pooled grouped_03 before concluding.

### grouped_03 additional pre-registration — 2026-12-18 12:23:55 +01:00

Registered after inspecting fold 0, seed 42, before inspecting any other fold results. Both additional arms use the arithmetic mean of held-out log-mel and PCEN language logits, with equal weights across front ends and seeds 42 and 43. Neither uses the optional CNN or rare-class bias.

- **fusion_A** uses only the log-mel clip-level category logits averaged across seeds.
- **fusion_B** uses the normalized per-class category stacker over the seed-averaged log-mel clip logits, seed-averaged PCEN clip logits and grouped_01 DSP category logits. Each held-out fold uses weights fitted on the other four folds' OOF predictions.

Evaluate both alongside the existing arms on all five frozen folds. Primary metric is pooled OOF weighted macro-F1 over all 3,113 clips. Report fold mean and sample SD secondarily. The original primary stack remains unchanged. These additions are informed by fold 0 and are not independent confirmation on that fold.

### grouped_03 required arms — automated results

Primary pooled weighted F1 0.5542, language 0.6300, category 0.5037. Pooled big-three 0.9288, es 0.3636, zu 0.0000. Fold mean 0.5518 ± 0.0438. Nested rare-bias diagnostic 0.6113. Seeds 42/43, 20,000 updates per network, GPU elapsed 13847.9 seconds including embedding for 20 network fits. [Metrics, counts and confusion matrices](grouped_03/required/report.md) and [individual timings](grouped_03/required/runtime.csv). Selection and independent review pending.

### grouped_03 additional fusion results

- fusion_A pooled weighted F1 0.53082, language 0.62748, category 0.46638, fold mean 0.52561 ± 0.03760.
- fusion_B pooled weighted F1 0.55323, language 0.62748, category 0.50374, fold mean 0.55089 ± 0.04211.

[Full validation report](grouped_03/required/report.md)

### grouped_03 optional CNN extension — automated results

Primary pooled weighted F1 0.5531, language 0.6270, category 0.5037. Pooled big-three 0.9238, es 0.3636, zu 0.0000. Fold mean 0.5508 ± 0.0408. Nested rare-bias diagnostic 0.6302. Seeds 42/43, 20,000 updates per network, GPU elapsed 16800.5 seconds including embedding for 30 network fits. [Metrics, counts and confusion matrices](grouped_03/extended/report.md) and [individual timings](grouped_03/extended/runtime.csv). Selection and independent review pending.

## Claude Code review — grouped_03 final (2026-12-18)

Compliance: pass (train-only, frozen folds, no test, no submission, weights safetensors).

1. **stack_bias +.077 is three Zulu clips.** Language confusion is identical with and without bias except zu (0 → 3/5 correct). zu F1 .75 is worth 0.4 × .75 / 5 = .060 of the .077. Five zu clips, likely one video, bias fitted on shared OOF. Treat .630 as noise-inflated; realistic grouped-CV level is about .55–.59.
2. **Stable signals:** big-3 language ≈ .92 (ar↔en and fr→ar are the main errors); category ≈ .52; DSP category logits still beat the clip-level net category (.522 vs .46–.48). Seeds disagree on es/zu, which shows how fragile they are.
3. **Codex's research list:** correct on categories being the main gap, but #9 overstates calibration (see 1), and #1/#3 (topic without ASR, self-supervised units) are high-effort, uncertain-return projects.

**Decision needed first: calibrate grouped CV against the public leaderboard.** We have zero submissions. The 80% leader suggests either (a) test videos share channels/speakers with train, making our channel-blind grouped CV too pessimistic, or (b) a much better semantic model. These lead to opposite strategies. One honest submission answers it.

Recommendation — submission_01:
- Minimal verified bundle: train.sh trains logmel x-vector (seeds 42, 43) + DSP category MLP on all 3,113 clips, step count as grouped_03; predict.sh per-clip, deterministic, safetensors only; no rare-class bias. Check shuffled-IDs and half-test invariance locally. SHA-256 in the submission description.
- Compare public LB to grouped-CV (~.56–.59) and random-fold CV (rerun the same pipeline on comparison/ random folds).
  - LB near random-fold score: test shares sources with train. Optimize on random-fold CV too; channel cues learned by the model are fine, but never explicitly match test clips to train sources (rule 2). Confirm with a mentor.
  - LB near grouped score: the semantic/category research list becomes the priority.

## submission_01 — 2026-12-18, local verification passed

The user selected log-mel x-vector language and DSP category mean logits for the first candidate. This follows the grouped_03 final review. The matching grouped_03 logmel_dsp pooled OOF score was 0.5632. No rare-class bias. No Kaggle upload or submission. No public score.

Run submission_01 from Challenge 4 with Git Bash and Python 3.11.15 on the RTX 3070 Laptop GPU. DATA_DIR points to data, OUT_DIR to submission_01/bundle/weights, SEED=42. Ran bash submission_01/bundle/train.sh. All five models were fitted from scratch on 3,113 clips after excluding silent train_1443, train_2005 and train_2088. Audio and labels came only from the provided training files. The code contains no network calls. No OS-level network block was applied.

- Two 5,355,654-parameter x-vectors, seeds 42/43, 20,000 steps each (316.09 and 311.44 seconds), batch 24, four-second windows, grouped_03 augmentations and warmup/cosine schedule. Predictions use all fixed windows and mean seed logits.
- Three 147,473-parameter grouped_01 DSP MLPs, seeds 42/43/44, 24 epochs each. Predict exactly one category from the mean category logits. Total 11,153,727 trainable parameters. Five safetensors files only, 11,183,501 stored scalars.
- python -B -u submission_01/repeat.py repeated feature extraction and all three DSP fits independently. Maximum absolute tensor difference 0.0 for every DSP seed. X-vectors were not retrained a second time.
- python -B -u submission_01/verify.py ran bash predict.sh using DATA_DIR, WEIGHTS_DIR, TEST_CSV, OUT_CSV. Verified sample header, 1,414 unique matching IDs, valid label_map.json labels and no fallback on competition clips. Silent, corrupt and missing fixtures all returned ar/education. All 1,414 shuffled IDs and 707 randomly retained IDs (seed 42, separate half-size test directory) matched exactly. Initial verification counted two fixtures in the subset directory. Isolating the fixtures fixed the verifier. The complete rerun passed with the original archive and CSV hashes. No threshold or model changes after inspecting counts.
- Language counts: ar 846, en 397, es 1, fr 165, zu 5.
- Category counts: autos_vehicles 8, comedy 2, education 674, entertainment 133, film_animation 12, howto_style 3, news_politics 49, nonprofits_activism 31, people_blogs 185, science_technology 301, sports 16, travel_events 0.

[Bundle](submission_01/bundle.zip) SHA-256 E722D9A1A1916500AD90F82EC7C0DCB13C6B02F6ADAB31DB22D4AB3342D4B32B

[CSV](submission_01/submission.csv) SHA-256 5C5F48301229565FAABD44A5F361B693EC6A14886D091D08E07C27104F994968

[Training log](submission_01/train.log) · [Reproducibility log](submission_01/repeat.log) · [Initial check](submission_01/verify_initial.log) · [Final checks](submission_01/verify.log) · [Source freeze](submission_01/frozen.json)

## Claude Code review — submission_01 (2026-12-18)
Independently checked: bundle.zip SHA-256 e722d9a1a1916500ad90f82ec7c0dcb13c6b02f6adab31db22d4ab3342d4b32b matches; 11 files, weights are 5 .safetensors, no pickles/npy/csv/audio; train.sh/predict.sh read DATA_DIR/OUT_DIR/SEED and DATA_DIR/TEST_CSV/WEIGHTS_DIR/OUT_CSV; no network/pretrained calls found; CSV 1,414 unique test IDs, allowed labels only, no empty categories. Approved for upload. Expected grouped-CV equivalent ≈ .56 (logmel_dsp without bias). Zero travel / one es prediction noted; not tuned.

## submission_01 result (2026-12-18)
Submitted by Claude Code via browser on the user's request (account runner-duckk). Public LB 0.50070 (about 34% of test). Grouped-CV estimate was about .56, so the LB tracks grouped CV (slightly below); test sources do not share channels with train in a way the model exploits. Leaderboard at submission time: 1st .7528, 5th .7086, 6th .6690, 9th (us) .5007. About 17 h left. Submissions remaining today: 4.
Implication: the gap is content/category modelling and rare-class handling, not validation pessimism.

## Claude Code session (Codex out of usage) — submissions S2/S3 and DSP augmentation (2026-12-18 evening)

Experiments (all on grouped_01 folds, pooled OOF):
- **aug_dsp** (aug_dsp/features_aug.py, cv.py): DSP MLP (submission_01 recipe, seeds 42/43/44) trained on original + 4 augmented feature copies per clip (sub-crop 60–100%, speed 0.9–1.1, ±6 dB smooth EQ, same-fold clip noise 8–25 dB SNR). Validation on original audio only. Paired with the same code without augmentation:
  orig: language .5801, category .5216, weighted .5450 · aug: language .6069, category .5454, weighted .5700.
- **Track B** (trackb/trackb.py): category-primary MIL net, 10 s crops ×4 per clip, attention pooling, sqrt-inverse category sampling, 6k steps. Fold 0 category .499 vs DSP .523. Running remaining folds.
- Test inference of all 30 grouped_03 fold networks + clip MLPs (submission_02/infer.py) validated against stored OOF logits on 24 train clips (max abs diff ≤ .013, argmax identical). Bundle predict.sh re-run on 48 shuffled test clips: 100% identical rows.
- Rare-language bias (lbias) changes zero test predictions (zu already 5); not submitted.

Submissions (public LB, ~34% of test):
| ID | Change vs previous | Public | Bundle SHA-256 |
|---|---|---:|---|
| S1 submission_01 | logmel x-vector ×2 + DSP | .50070 | e722d9a1…4b32b |
| S2 stack_dsp | language: 30-net fold-ensemble stack (50 clips changed) | .50460 | 71489e72…9f5286 |
| S3 stack_dspaug | category: augmented DSP (180 clips changed) | .53999 | ff2dc608…0a5d14 |

Reading: language ensemble ≈ +.004 (language not the bottleneck); augmented DSP category +.035 (larger than CV +.014×… weighted). Feature-level augmentation is the strongest lever found so far. Bundles: submission_02/bundle_*.zip; train.sh is still a staged recipe and must become one runnable command before final selection.
| S4 stack_blend | category: mean log-softmax(augmented DSP, Track B MIL) (70 clips changed vs S3) | .58134 | 5f8f56f6…6e3d61 |

S4 evidence: pooled grouped OOF category .5454 (DSP-aug) / .4862 (Track B) / .5928 (equal blend, weight fixed a priori); weighted with stack language .5781 / .5425 / .6065. Bundle e2e on 48 shuffled test clips identical. LB rank after S4: 7th.

Rejected on grouped OOF (not submitted):
- DSP + test-time augmentation (5 views): category +.003, language −.006. Noise; dropped.
- DSP trained on 6 story-corrupted copies (aug_dsp/corrupt.py: hiss, crackle, babble, wow/flutter, band-limit, reverb, dropouts, clipping): category .5089 vs .5454 plain augmentation; in blend .5739 vs .5928. Validation is clean train audio, so heavier test corruption cannot be excluded, but no evidence supports it.
- Adding grouped_03 clip MLPs or un-augmented DSP to the S4 blend: .571 vs .593.

### train.sh made runnable (Claude Code, 2026-12-18 ~20:25)
submission_02/train.sh is copied into every bundle by make_bundle.py. It rebuilds all weights in one command (DATA_DIR, OUT_DIR, SEED=42) inside $OUT_DIR/work: features, prepare, groups (folds.csv hash asserted), mlp DSP OOF, mel cache, grouped_03 segments+pipeline, submission_01 DSP, augmented DSP, Track B, then collects weights with bundle names. grouped_03/pipeline.py gained FORCE_CNN=1 (default behaviour unchanged) because its CNN arm was gated on a wall-clock budget ending 2026-12-19 09:30 UTC, which would have broken a later rerun.
Test: stages 1-5 run from a fresh bundle into scratch (TRAIN_STOP_AFTER=5): train_features.npz, inputs.npz, DSP.npz, lengths.npy and mel.bin are bit-identical to the originals; folds.csv hash b2ec71ce…dab reproduced. GPU stages 6-9 not yet replayed (~8-10 h); do this before final selection if time allows.

### Review of clutch_plan.md items (Claude Code, ~20:40)
- Plan item 1 (train.sh): already closed, see section above; folds.csv regenerates from training audio with identical hash.
- predict.sh now removes its temp dir (trap on EXIT) for future bundles. S4 bundle unchanged.
- S4 blend per-class OOF (label-union macro, sklearn default): rare classes are under-predicted with high precision (comedy P1.00/R.33, sports .63/.36, news .57/.42, howto .57/.29); education over-predicted 1746 vs 1651.
- Probability pooling instead of log-softmax sum: .5824 vs .5928. Rejected.
- Nested per-class additive bias (coordinate search on 4 folds, scored on held-out fold): pooled .5721 vs .5928; fold gains on 3/4 offset by losses on 0/1/2; bias SD up to .8. Rejected: not stable.

### Track B seeds and v2 (Claude Code, ~21:15), pooled grouped OOF, category macro-F1, S4 language fixed
| Track B member(s) | alone | blend with DSP-aug (equal log-softmax) |
|---|---|---|
| v1 seed 42 (S4) | .4862 | .5928 |
| v1 seed 44 | .4963 | .5854 |
| v1 seed 45 | .4941 | .5939 |
| v2 seed 43 (log-mel corruptions) | .4829 | .5986 (gain only on fold 1) |
| v1 seeds 42/44/45 mean | .5270 | .5940 (weighted .6072) |
| v1x3 + v2 mean | .5278 | .5909 |
v2 shows no gain over the v1 seed range (.486-.496 alone). Seed ensembling strengthens Track B alone (+.04) but the blend saturates (+.001). Bar for tonight's last submission (+.01) not met.

### 12-view augmented DSP (Claude Code, ~21:30)
Grouped OOF, DSP alone: 4 views category .5454 / language .6069; 12 views (features.npz + features_b.npz, 8 extra views seed group 2) category .5717 / language .6057. In blend with Track B (S4 language): a4+t1 (S4) .5928; a12+t1 .5998; a12+t3 .5973; a4+t3 .5940. Fold changes are mixed (a12+t1 vs S4: +.076, -.011, +.008, -.059, +.011).
Candidate bundle_blend12x3 (12-view DSP full-data dspaug12_0-2 + Track B seeds 42/44/45): 61 category changes vs S4, language identical; sha256 e263af8a670d5e9a91155e54b4f6aadf0f3e17c0b25ab180bb876623385188ca. train.sh updated to rebuild these members.
Half-set check (707 shuffled test clips through bundle_blend12x3/predict.sh vs full CSV): language and category 100% identical. Not submitted pending user decision.
| S5 blend12x3 | category: mean log-softmax(12-view augmented DSP, Track B seeds 42/44/45) (61 clips changed vs S4) | .58999 | e263af8a…5188ca |

S5: +.0087 public over S4 with OOF +.0045. More views and more seeds transfer to the leaderboard; the stronger components help a bit more on test than OOF suggested. Daily budget used (S1-S5); resets ~00:50 local.

### Absolute-level Track B, all 5 folds (Claude Code, ~23:00), pooled grouped OOF, S4 language fixed
trackb/trackb_abs.py = Track B v1 plus an uncentered log-mel view (160 input channels, 2,708,371 params), seeds 42/44, logs trackb/trackb_abs42.log, trackb_abs44.log.
Alone: category .4333 (s42), .4120 (s44); v1 2-seed .5146 vs abs 2-seed .4515. Weaker alone.
Blends with 12-view DSP (a12): S5 a12+t3 .5973 (weighted .6092); a12+abs2 .6066; a12+(t3+abs2)/2 .5946; a12+t3+abs2 (equal three-way) .6160 (weighted .6204), folds .656/.621/.515/.595/.445 vs S5 .642/.604/.509/.612/.367. Three of the four blend rules were inspected after seeing results; treat +.019 as optimistic. 4 of 5 folds up, fold 4 drives half of it.
Post-mortem written to postmortem.md: language es/zu (F1 .36/0) is the largest lever; domain-shift hypothesis rejected (corrupted held-out clips collapse DSP to language .35 / category .20, but public .59 is close to clean OOF .61).
Per clutch_plan.md shared priority, no new Challenge 4 GPU training until Plankton has its block.

### S6 candidate built (Claude Code, ~23:35)
Variant stack_blend3: S4 language; category = log-softmax(12-view DSP dspaug12_0-2) + log-softmax(Track B v1 seeds 42/44/45) + log-softmax(absolute-level Track B seeds 42/44), equal weights. Pooled OOF category .6160 (S5 .5973; optimistic, see above).
CSV submission_02/sub_blend3.csv: 1414 rows, IDs = test.csv, labels valid; vs S5 language 0 changes, category 42 changes.
Bundle submission_02/bundle_blend3.zip sha256 c7ab875e040cbf6d72353035fe54dff1d3dbdb5fa72263829589fc024174d3f2 (91 safetensors). train.sh adds trackb_abs.py seeds 42/44.
Check: predict.sh on 48 shuffled test clips matches the full CSV 100% (language and category), no errors. 707-clip half-set check deferred: GPU busy with Plankton; S5 passed it on the same code path. Not submitted.

### Local benchmark (Claude Code, 2026-12-19 ~00:30): benchmark/bench.py
Mirrors the official Evaluation page: 0.4 language macro-F1 + 0.6 categories macro-F1, each over the union of true and predicted labels; categories are MULTI-LABEL (pipe-separated, per-label F1). Train truth is single-label (0 of 3116 rows have pipes). Data: pooled grouped OOF (3,113 clips). Matches sklearn macro-F1 exactly on single-label predictions.
Calibration against public: S2 .5638 / S3 .5781 / S4 .6065 / S5 .6092 OOF vs public .5046 / .5400 / .5813 / .5900; rank order agrees 4/4; public minus OOF -.059, -.038, -.025, -.019 (mean -.035, shrinking as models improve). Public-like draws (34% of proxy groups) span roughly ±.09 around the mean: the public LB alone cannot separate candidates closer than that.
Paired group bootstrap: S5-S4 +.0036 (P .60); S6-S5 +.0103 (P .90).
Multi-label lever (second category when probability ≥ tau), nested over folds: global tau gives no gain (S5 -.0006, S6 -.0006, P .46); rare-class-only second labels (support < cap) nested +.0137 category / ~+.008 total on S6, P(gain) .74. Below the gate (.85); rule chosen after the global test, so post hoc. Not adopted.
Language back-end test (research: Snyder 2018 LDA/Gaussian back-end): per fold, standardise + length-normalise each grouped_03 x-vector's 768-d embedding (logmel/pcen/cnn × seeds 42/43), shrinkage LDA (shared-covariance Gaussian) fit on training-fold clips, held-out log-probs summed over the 6 nets. Language macro-F1 .6340 (empirical priors), .6328 (sqrt or uniform priors) vs softmax stack .6270. Gain is on ar/en/fr (.95/.94/.92); es .36 and zu 0 unchanged, es/zu predicted 2/0 times even with uniform priors. Embeddings do not carry transferable es/zu evidence across unseen videos.
Benchmark sanity per validation research: every public score S2-S5 lies inside its simulated 5-95% public band; all four sit below the band mean (offset ≈ -.035), consistent with a harder test or residual group leakage in OOF.

### S7 candidate: post-hoc logit adjustment (Claude Code, 2026-12-19 ~01:15), benchmark/bench.py
Research basis: Menon et al. logit adjustment (report reports/From scratch audio few shot methods.md, long-tail section). One parameter per head: logits - tau * log(train class prior). tau grid {0,.1,.2,.3,.4,.5,.7,1}, chosen inside each outer fold on the other four folds.
Nested results on S6 components: language .6270 -> .7335 (zu F1 0 -> .60: 3/5 zu clips found; es .36 -> .29; 2 ar->zu false positives); category .6160 -> .6550 (nested tau .2 in 4-5 of 5 folds). Total .6204 -> .6864; paired group bootstrap +.0623, 90% CI [+.0177, +.1030], P(gain) .97; public-like draws mean .6084 -> .6556, P(S7 > S6 per draw) .83. Final tau = .2 on both heads (full-OOF optimum and the nested modal choice); full-OOF score at tau .2: .7042 (in-sample, optimistic).
Test effect: language 19 changes vs S6 (ar -> fr mostly; zu stays 5, es 1, so the OOF zu gain may not transfer); category 35 changes (education down, rare classes up). Drift check: test vs OOF prediction shares differ >5 pt for ar (+11.5), en (-7.0), education (-8.5); the same shift exists in every submission since S2, while public tracked OOF with a stable offset, so treated as a test mix difference rather than a model fault.
CSV submission_02/sub_blend3_tau.csv valid (1414 rows, test IDs, labels). Priors from train.csv in weights/priors.safetensors (submission_02/make_priors.py, added to train.sh). Bundle submission_02/bundle_blend3_tau.zip sha256 a8c659c620a6c34ee56f0c246735f7a5e5510aed4353405ad0d7af3bd5705048. Gate: items 1-5 pass (item 1: rule from research before testing; two heads share one mechanism); item 6 half-set check pending (needs ~10 min GPU). Not submitted.
S7 half-set check (707 shuffled test clips through bundle_blend3_tau/predict.sh vs full CSV): exit 0, no errors, language and category 100% identical, IDs and order preserved. All gate items pass. Not submitted; awaiting user decision.

### S7 verification record for Codex review (Claude Code, 2026-12-19 ~01:10)
- Archive submission_02/bundle_blend3_tau.zip sha256 a8c659c620a6c34ee56f0c246735f7a5e5510aed4353405ad0d7af3bd5705048 (recomputed, matches .sha256). 132 files, 92 weights, all .safetensors (incl. weights/priors.safetensors); predict.sh calls assemble variant stack_blend3_tau.
- Unpacked bundle_blend3_tau/ is byte-identical to the zip (132/132 files, no extras), so the half-set replay ran on the archived content.
- Prediction parity: 707 shuffled test clips (submission_02/e2e_half.csv) through predict.sh, log submission_02/e2e/half.log (0 errors/warnings/tracebacks, fallback 0), output e2e/half.csv identical to sub_blend3_tau.csv on language and category, IDs and order preserved. Earlier 48-clip shuffled replay passed for S6 on the same code path.
- Retraining evidence (separate from prediction parity): train.sh stages 1-5 replayed from a fresh bundle into scratch on 2026-12-18 (TRAIN_STOP_AFTER=5) and reproduced train_features.npz, inputs.npz, DSP.npz, lengths.npy, mel.bin bit-identically and folds.csv hash b2ec71ce…dab. GPU stages 6-9 and the priors step have NOT been replayed end to end (~8-10 h GPU). Full offline rebuild therefore unverified.
- Scores: S7 grouped OOF .6864 (nested tau) vs S6 .6204; three zu clips drive part of the language gain; S6 and S7 flag the same five test IDs as zu. S5 public .58999 remains the control. Not submitted.

### Independent re-check of the S7 record (Claude Code, Challenge 2 session, 2026-12-19 ~01:25)
Requested by the top-level handoff (claude_code_next_run.md, "Close the Noisy Tongues verification"). Recomputed `sha256sum submission_02/bundle_blend3_tau.zip` = a8c659c620a6c34ee56f0c246735f7a5e5510aed4353405ad0d7af3bd5705048, equal to submission_02/bundle_blend3_tau.sha256 (zip mtime 12-19 00:13, unchanged since the replay). Replay log submission_02/e2e/half.log: 0 lines matching error/traceback/warn. e2e/half.csv vs sub_blend3_tau.csv: 707 rows, 0 language and 0 categories mismatches. This confirms prediction parity only. Retraining evidence is unchanged: CPU stages 1-5 reproduced bit-identically on 2026-12-18; GPU stages 6-9 and the priors step have not been replayed end to end, so the full offline rebuild remains unverified. S5 public 0.58999 stays the control; S7 not submitted (user hold).

### S7 offline rebuild check (Claude Code, 2026-12-19 01:35-01:50). Retraining evidence only, separate from prediction parity
- Scratch copy: rebuild_s7/bundle/ unpacked from submission_02/bundle_blend3_tau.zip (sha256 a8c659c6…5048, unchanged; sub_blend3_tau.csv sha256 3fd6c888…8c89, unchanged). Only the scratch copy was edited: train.sh stage 7 sets STAGE7_DSP_ONLY=1; code/submission_01/bundle/train.py exits after fit_dsp when that variable is 1 (the two x-vectors net0/net1 are never collected by the bundle).
- Stage 7 (DSP-only), CPU: `cd rebuild_s7/bundle/code/submission_01/bundle; DATA_DIR=<Challenge 4>/data OUT_DIR=rebuild_s7/s7dsp SEED=42 STAGE7_DSP_ONLY=1 PYTHONHASHSEED=0 python -u train.py`, exit 0, 2 min 21 s, log rebuild_s7/s7dsp/stage7.log. dsp0, dsp1, dsp2: 10 tensors each, 148,345 stored values each, all tensors equal (max abs diff 0.0) and files byte-identical to weights/dsp0-2.safetensors. PASS.
- Priors: `python rebuild_s7/bundle/code/submission_02/make_priors.py data/train.csv rebuild_s7/priors_rebuilt.safetensors`: counts language [1454, 1064, 9, 584, 5], category [12, 6, 1654, 181, 28, 14, 113, 56, 363, 652, 33, 4]; file byte-identical to weights/priors.safetensors. PASS.
- Verified retraining coverage now: stages 1-5 (2026-12-18, bit-identical), stage 7 DSP, priors. Not replayed: stage 6 (grouped_03 x-vectors, clip MLPs, stacks), stage 8 (dspaug0-2, dspaug12_0-2), stage 9 (Track B mil_*, milabs_*).
- Time budget from existing logs on the shared RTX 3070: stage 6 pipeline 16,630 s (4.6 h); stage 9 about 4 h (mil ~40 min per seed x 3, milabs ~58 min per seed x 2); stage 8 about 20 min (feature views 375 s + 651 s plus fits); stages 1-5 under 1 h. Full run about 10 h against about 9.9 h to the 11:45 deadline at 01:50. A full rebuild cannot finish with margin before the deadline; not launched. No predict.sh replay with rebuilt weights exists yet.

### S7 component check: Track B stage 9, fold 0 seed 42 (Claude Code, 2026-12-19 01:52-01:58). One component only; full offline reproducibility still unverified
User decision: GPU to Noisy Tongues; skip the ~9 h full rebuild before 11:45; replay one stage-9 fold/seed instead. Submissions on hold.
- Fresh scratch work dir rebuild_s7/tb_f0s42/: trackb/*.py and RULES_GUARD.md copied from the extracted S7 bundle (rebuild_s7/bundle/code, trackb.py identical to repo); grouped_01/folds.csv, grouped_02/mel.bin and lengths.npy copied from the repo (stages 1-5 previously reproduced these bit-identically; mel.bin sha256 prefix 2fff955a matches); grouped_02/net.npz rebuilt as the train.sh id stub.
- Command (original recipe, GPU otherwise idle): `cd rebuild_s7/tb_f0s42; PYTHONHASHSEED=0 python -u trackb/trackb.py 0 42`, exit 0, wall 6 min 14 s (original run 668 s on the shared GPU). Log rebuild_s7/tb_f0s42/replay.log, no errors or warnings; final step-6000 loss 0.7278 and fold metrics (category macro-F1 0.4989, language 0.5204) equal the original log.
- Weights: rebuilt trackb/mil_0_42.safetensors byte-identical to bundle weights/mil_0_42.safetensors (80 tensors, 2,571,934 stored values, max abs diff 0.0).
- Held-out predictions: fold 0 OOF logits (623 clips) bit-equal to the original trackb/mil_0_42.npz, same ids and order; run json differs only in `seconds`.
- Reading: Track B training is bit-deterministic on this machine with the bundled code. Verified retraining coverage: stages 1-5, stage 7 DSP, priors, and 1 of 25 stage-9 Track B nets. Not replayed: stage 6 (grouped_03), stage 8 (augmented DSP), the remaining 24 Track B nets (mil seeds 42/44/45 other folds, milabs 42/44). A predict.sh replay with rebuilt weights has not been run, since only one net was rebuilt (it is identical, so predictions using it are unchanged by construction).

### S7 component check: stage 8 augmented DSP replay + rebuilt-weight half-set check (Claude Code, 2026-12-19 02:01-02:45). Full offline reproducibility still unverified
Codex request: replay stage 8 in fresh scratch with the exact archived train.sh commands, verified folds and training audio only; rebuild augmentation features from raw audio; compare all six DSP safetensors; then swap rebuilt weights into a bundle copy and rerun the 707-clip shuffled half-set check.
- Scratch work dir rebuild_s7/s8/: aug_dsp/*.py and submission_01/bundle/*.py from the extracted S7 bundle (aug_dsp scripts identical to repo), RULES_GUARD.md, grouped_01/folds.csv (sha256 b2ec71ce…dab), data/train.csv, data/train as a junction to Challenge 4/data/train (training audio only). Env as train.sh: PYTHONHASHSEED=0 FORCE_CNN=1.
- Commands (archived train.sh stage 8, run from rebuild_s7/s8), log rebuild_s7/s8/stage8.log, 0 error/warning lines:
  - `python -u aug_dsp/features_aug.py 4`: exit 0, 662 s
  - `python -u aug_dsp/train_full.py`: exit 0, 45 s
  - `python -u aug_dsp/features_aug.py 8 features_b.npz 2`: exit 0, 1102 s
  - `python -u aug_dsp/train_full.py features.npz features_b.npz --prefix=dspaug12_`: exit 0, 137 s
  Stage 8 total 1946 s (32 min) on CPU.
- Features rebuilt from raw audio: features.npz (3113, 5, 436) and features_b.npz (3113, 9, 436) bit-equal to aug_dsp/ originals, ids equal.
- Weights (sha256 list in rebuild_s7/s8/rebuilt_sha256.txt); each 10 tensors, 148,345 stored values, max abs tensor diff 0.0, byte-identical:
  - dspaug12_0 d8bbe1f8c0b23df742677275400345c1f8ec5b44aa5d002a66e4294147ed52f6 = S7 archive
  - dspaug12_1 31ce2b71655c5aee353968702dc9b77d750bdbb16be51f2289741ae5eb97e306 = S7 archive
  - dspaug12_2 0ddba723d14545abeb9db3d6d6e2dd5df478e44908630469775d5065fad094b7 = S7 archive
  - dspaug0 511657a5aafd2d62103a8b47deda6c5741cc1386895dd78dbdc6a09867d86c93 = S4 archive (bundle_stack_blend) and aug_dsp/
  - dspaug1 82813a254714b5cb16cae39423b18e2a86e3c5819dda6f4e961c74973992849f = S4 archive and aug_dsp/
  - dspaug2 a00e4df73e66d830ea4eb3d62887984cc5a823d2021440ec3593de6d908e8b3d = S4 archive and aug_dsp/
- Finding (no action): S7 weights/ holds dspaug12_0-2 only; train.sh stage 8 also trains dspaug0-2 and its collect step copies them, so a full train.sh run writes 95 safetensors versus 92 in the archive. predict.sh never reads dspaug0-2, so predictions are unaffected.
- Swap check: fresh extraction rebuild_s7/bundle_s8swap/ with rebuilt dspaug12_0-2, dsp0-2 (stage 7), priors and mil_0_42 (stage 9 fold 0 seed 42) copied into weights/ (92 files). `DATA_DIR=data TEST_CSV=submission_02/e2e_half.csv WEIGHTS_DIR=<bundle_s8swap>/weights OUT_CSV=rebuild_s7/e2e_s8/half.csv bash predict.sh`: exit 0, 572 s, log rebuild_s7/e2e_s8/half.log (0 error/warning/traceback lines, fallback 0). 707 rows, shuffled ids match and keep input order, 0 language and 0 category mismatches against submission_02/sub_blend3_tau.csv. PASS.
- Originals intact: bundle_blend3_tau.zip a8c659c6…5048, sub_blend3_tau.csv 3fd6c888…8c89.
- Retraining coverage now verified: stages 1-5, stage 7 DSP (dsp0-2), stage 8 (all six DSP MLPs plus both feature caches), priors, stage 9 mil_0_42 (1 of 25 Track B nets). Unverified: stage 6 (grouped_03: 30 x-vector nets logmel/pcen/cnn x 5 folds x seeds 42/43, 20 clip MLPs, 10 stack heads; about 4.6 h GPU) and the other 24 stage-9 nets (mil folds 1-4 seed 42, mil folds 0-4 seeds 44/45, milabs folds 0-4 seeds 42/44; about 4 h GPU). Submissions on hold.

### Phase 1: S7 score audit, retrospective ablation of tau = 0.2 (Claude Code, 2026-12-19 ~03:10)
Script benchmark/audit_s7.py, output benchmark/audit_s7.txt. Saved grouped OOF logits, folds b2ec71ce…dab, official metric (0.4 lang + 0.6 cat macro-F1 over the label union), bundle priors (full training counts). Tau was selected before this audit, so in-sample numbers are optimistic; the nested estimate remains .6864.
| cand | total | lang | cat | per-fold totals | paired vs S6 (mean [5%, 95%], P) |
|---|---|---|---|---|---|
| S5 | .6092 | .6270 | .5973 | .679 .583 .610 .591 .502 | -.0106 [-.0227, +.0027] P .094 |
| S6 | .6204 | .6270 | .6160 | .688 .593 .613 .580 .549 | |
| S6 + language tau | .6808 | .7781 | .6160 | .769 .675 .614 .660 .548 | +.0588 [+.0011, +.0812] P .985 |
| S6 + category tau | .6438 | .6270 | .6550 | .682 .638 .623 .648 .535 | +.0245 [-.0009, +.0474] P .937 |
| S7 (both) | .7042 | .7781 | .6550 | .764 .720 .624 .727 .534 | +.0832 [+.0319, +.1217] P .999 |
- Language: tau changes only zu among the rare languages (zu TP 0 -> 3, FP 0; es unchanged 2/9; ar FP 120 -> 105, fr FN 91 -> 77). Dropping all 4 zu proxy groups leaves a language gain of +.0010 (weighted +.0004). The three zu hits sit in three single-clip groups (598, 599, 600). On test, S6 and S7 flag the same five zu IDs, so the language gain is not expected to transfer beyond the ar/fr shifts, which are neutral on OOF.
- Category: per-fold effect mixed (fold 0 .656 -> .647, fold 1 .621 -> .696, fold 2 .515 -> .531, fold 3 .595 -> .707, fold 4 .445 -> .422). Comedy TP 1 -> 5 of 6 (six single-clip groups) drives most of it: dropping the comedy groups turns the category effect to -.0144; dropping the 29 groups of the four rarest classes (comedy, travel, autos, howto) turns it to -.0449. Dropping travel, howto, film or sports groups instead leaves +.036 to +.050.
- Reading: both head gains rest on fewer than ten rare clips (3 zu, about 4-5 comedy). The category change passes the gate numerically (+.0245 weighted, P .937) but is not well supported across groups or folds; the language change has no expected test effect. S7's expected public gain over S6 is small and uncertain; S7 remains the candidate control only because no better-supported candidate exists. Future candidates should target errors with many groups behind them (entertainment FN 85, news_politics FN 66, people_blogs FP 105, education FP 168).

### Phase 3 pre-registration: Track B clip pooling ablation (written before any score, 2026-12-19 ~03:15)
- Hypothesis: attention pooling over crops lets a few crops dominate; frequent clip-wide categories may need broader evidence. Change: clip pooling = unweighted mean + max over crop embeddings (768-d, same head sizes) instead of attention mean + std. Everything else identical to trackb.py: crops (T 500, K 4, B 8), 6000 steps, augmentation, sampler, loss weights, folds b2ec71ce…dab, seed 42. Script trackb/trackb_mm.py, keys milmm_<fold>_42. Known asymmetry: training pools 4 crops, inference pools all 2.5 s-hop crops, so the max statistic sees more crops at test time (same as the attention model's crop count shift).
- Comparisons (category head only, language fixed to the S7 language path):
  1. Alone: milmm_*_42 vs mil_*_42 pooled OOF category macro-F1 (union metric), per fold.
  2. Blend, fixed before scoring: S7 category with milmm added as a fourth equal member, cat = mean(ls(dsp_aug12), tb_x3, tb_abs2, ls(milmm)) - 0.2 * log prior; compared with S7 (three members, same tau and priors) by weighted OOF and paired group bootstrap.
- Promotion rule (SUBMISSION_GATE.md): weighted OOF gain >= +0.010 and P(gain) >= 0.85, plus a group-sensitivity check like phase 1. Otherwise keep the current blend.

### Phase 2: stage 6 component replay logmel_0_42 + clip_logmel_0_42 (Claude Code, 2026-12-19 02:58-03:04)
- Fresh scratch rebuild_s7/s6/: grouped_03/*.py from the extracted S7 bundle (identical to repo), RULES_GUARD.md, grouped_01/folds.csv (b2ec71ce…dab) and inputs.npz, grouped_02/mel.bin and lengths.npy, comparison/train_features.npz (all reproduced bit-identically by stages 1-5), data/train.csv, grouped_02/net.npz as the train.sh id stub. Env PYTHONHASHSEED=0 FORCE_CNN=1.
- `python -u grouped_03/segments.py` (train.sh stage 6 first command): grouped_03/features.npz bit-equal to the repo copy.
- Driver rebuild_s7/s6/replay_member.py (scratch only) calls grouped_03/train.py run('logmel', 0, 42) inside the same dedicated CUDA stream as train.py __main__, then category.process('logmel', 0, 42), the clip head pipeline.py runs after each member. Command `python -u replay_member.py logmel 0 42 --clip`, exit 0, 320 s (training 275 s, embedding 28 s; original 943 s + 142 s on the shared GPU). Log rebuild_s7/s6/replay_logmel_0_42.log, 0 error/warning lines; logged losses equal the original grouped_03/train.log at every checkpoint (step 20000 loss 0.42395).
- logmel_0_42.safetensors: 74 tensors, 5,369,233 values, max abs diff 0.0, sha256 da3e7d8cf88d43c59bf5e4d8cf9d9d0eb6159197b3fe40d70f7d401680c21aa3, byte-identical to the S7 archive.
- clip_logmel_0_42.safetensors: 10 tensors, 470,716 values, max abs diff 0.0, sha256 136da0744fe9d4d399997ab2c0eab7f1d1f56cad52ca1bde0c548230fef6c24c, byte-identical to the archive.
- Held-out and embedding outputs: logmel_0_42.npz (language and embedding for all 3113 clips, counts) and clip_logmel_0_42.npz (623 fold-0 category rows) bit-equal to the originals; 0 prediction disagreements.
- Not replayed in stage 6: the other 29 x-vector members (logmel/pcen/cnn), 19 clip heads, and the extended stack heads (stack_language_0-4, stack_category_0-4).

### S7c: inventory-aligned cleanup of S7 (Claude Code, 2026-12-19 ~03:10). Separate candidate; S7 archive and CSV untouched
- Directory submission_02/bundle_s7c/ (fresh extraction of bundle_blend3_tau.zip), archive submission_02/bundle_s7c.zip, sha256 c4ddb6a1f1dff58888bcc1ff3510e9a27f55ddd5dcc72f108025c3644cf1e7ba (zipped like make_bundle.py: sorted paths, ZIP_DEFLATED). 132 files, same names as S7; only train.sh and code/submission_01/bundle/train.py differ. predict.sh, all prediction code and all 92 weights are byte-identical to S7.
- Changes: stage 7 runs with STAGE7_DSP_ONLY=1 (train.py exits after the three DSP MLPs; the two x-vectors net0/net1 are never collected); stage 8 drops the 4-view `train_full.py` fit (dspaug0-2, not read by predict.sh; features.npz from `features_aug.py 4` is still built because the 12-view fit uses it); collect copies dsp0-2 and dspaug12_0-2 only. dsp0-2 stay: code/submission_02/infer.py reads them for the stack's DSP input.
- Static inventory check: the collect section (cp replaced by echo) plus priors yields exactly the 92 archived weight names. The stage 7 DSP-only path was already exercised (rebuild_s7/s7dsp, byte-identical dsp0-2); the reduced stage 8 commands are a subset of the replayed ones (rebuild_s7/s8).
- Bundle facts: 92 weight files, all .safetensors, 192,620,917 stored values (limit 900,000,000). Reference CSV sub_blend3_tau.csv: 1414 rows, ids equal test.csv, unique, allowed labels only, no empty categories.
- Pending: exact CSV parity for bundle_s7c (full 1414 and 707 shuffled half) once the GPU is free.

### Phase 2 cont.: stage 9 absolute-level component replay milabs_0_42 (Claude Code, 2026-12-19 03:04-03:13)
- Fresh scratch rebuild_s7/tbabs_f0s42/ (trackb/*.py from the S7 bundle, trackb_abs.py identical to repo; folds, mel.bin, lengths.npy and the net.npz id stub as in the mil_0_42 check). Command `cd rebuild_s7/tbabs_f0s42; PYTHONHASHSEED=0 python -u trackb/trackb_abs.py 0 42`, exit 0, 555 s (original 676 s on the shared GPU), log replay.log, 0 error/warning lines, step-6000 loss 1.0936, fold 0 category macro-F1 0.4409, language 0.4974.
- milabs_0_42.safetensors: 80 tensors, 2,715,294 values, max abs diff 0.0, sha256 66459fa925e33c924ef26dbbc6cd27bd8dce5e78080f62760667cd3171833b7d, byte-identical to the S7 archive. Held-out fold 0 logits (623 clips) bit-equal to trackb/milabs_0_42.npz, same ids and order.

### Phase 3 result: Track B mean+max clip pooling REJECTED (Claude Code, 2026-12-19 03:14-03:40)
- Runs (repo trackb/, GPU otherwise idle): `PYTHONHASHSEED=0 python -u trackb/trackb_mm.py <fold> 42` for folds 0-4, all exit 0, 359/326/389/305/194 s (1573 s total), log trackb/trackb_mm.log, 0 error/warning lines. Outputs trackb/milmm_<fold>_42.{safetensors,npz,json}. Same params as mil (clipatt defined but unused).
- Scored exactly as pre-registered: benchmark/score_milmm.py, output benchmark/score_milmm.txt.
  - Alone, category macro-F1 (union): mean+max .4751 vs attention .4862; folds .424/.397/.418/.568/.343 vs .499/.455/.427/.485/.382 (worse in 4 of 5 folds, better only in fold 3).
  - Fixed 4-member blend vs S7 (language fixed): .7072 vs .7042, paired group bootstrap +.0022 [-.0056, +.0119] P .620; 90 category changes; without the 29 groups of the four rarest classes -.0029 (the small gain is travel_events 0.444 -> 0.571, i.e. one clip).
- Decision: fails the gate (+.010 and P .85). Keep the current S7 blend. No more Track B pooling or seed variants.

### Error analysis for the next category hypothesis (training OOF only, benchmark/s7_confusion.txt)
- The dominant S7 error is a sink into education: entertainment -> education 42 clips (21 groups), science_technology -> education 34 (21 groups), news_politics -> education 29 (4 groups), people_blogs -> education 23 (14 groups). Category macro-F1 by true language: ar .669, en .460, fr .441.
- Category frequencies depend strongly on language in train: education is 39% of ar clips but 66% of en and 65% of fr; people_blogs 22% of ar vs 1% of en; comedy, howto, travel and film exist (almost) only in ar. S7's single global category prior ignores this, and test is predicted ~60% ar vs 48% in train.
- Proposed next hypothesis (for Codex review before any run): language-conditioned category prior adjustment, cat - tau * log p(cat | predicted language), with p(cat | language) counted on training folds only and tau chosen by nested grouped CV, compared with S7 on the same OOF. It targets confusions spread over many groups rather than a few rare clips, and it adapts to the test language mix through per-clip predicted language (no cross-test statistics). CPU only.

### Phase 4: S7c exact parity and handoff (Claude Code, 2026-12-19 03:40-04:08)
- `cd submission_02/bundle_s7c; DATA_DIR=../../data TEST_CSV=<csv> WEIGHTS_DIR=<bundle_s7c>/weights OUT_CSV=../e2e_s7c/<n>.csv bash predict.sh`:
  - full test.csv (1414): exit 0, 1147 s, log submission_02/e2e_s7c/full.log (0 error/warning/traceback lines); e2e_s7c/full.csv byte-identical to sub_blend3_tau.csv.
  - 707 shuffled half (e2e_half.csv): exit 0, 558 s, log e2e_s7c/half.log (0 lines); ids match and keep input order, 0 language and 0 category mismatches.
- Hashes after the run: bundle_s7c.zip c4ddb6a1f1dff58888bcc1ff3510e9a27f55ddd5dcc72f108025c3644cf1e7ba; S7 bundle_blend3_tau.zip a8c659c6…5048 and sub_blend3_tau.csv 3fd6c888…8c89 unchanged.
- Offline training coverage for S7/S7c (same weights): reproduced byte-identically: stages 1-5, segments features, stage 7 dsp0-2, stage 8 (both feature caches, dspaug12_0-2 and dspaug0-2), priors, logmel_0_42 + clip_logmel_0_42, mil_0_42, milabs_0_42. Not replayed: stage 6 other 29 x-vector members (logmel 9, pcen 10, cnn 10), 19 clip heads, stack_language_0-4 and stack_category_0-4; stage 9 other 23 nets (mil folds 1-4 seed 42, mil 0-4 seeds 44/45, milabs folds 1-4 seed 42, milabs 0-4 seed 44). Every component family replayed so far is bit-deterministic.
- Submission budget per Challenge 4 AGENTS.md: 5 left (not re-verified on Kaggle). Nothing uploaded.
- Handoff: recommended candidate S7c (bundle_s7c.zip, predictions = S7, train.sh inventory = packaged weights). Strongest fallback S5 (public .58999, bundle_blend12x3 e263af8a…88ca). Expected public gain of S7 over S5 is uncertain: phase 1 shows both tau gains rest on fewer than ten rare clips; the S6 blend change (+.0103 weighted, P .90 vs S5) is the better-supported part.

### Pre-registration: language-conditioned category logit adjustment (S7L), written before scoring, 2026-12-19 ~04:20
- Diagnostic that shaped the rule (no candidate scored yet): S7 already predicts education at roughly the true per-language rate (pred vs true education share among predicted-language clips: ar .414 vs .396, en .665 vs .640, fr .752 vs .692), so the category model has learned a language-conditional prior. Logit adjustment should then remove the prior the model learned, p(cat | language), not the global p(cat). The alternative of adding log p(c|l) - log p(c) would push French clips further toward education and is not tested.
- Rule: cat = mean log-softmax of the S7 members (dsp_aug12, tb_x3, tb_abs2) - tau * log p~(cat | l^), where l^ is the clip's own S7 predicted language (per clip, deterministic; no cross-test statistics) and p~(c | l) = (n_cl + 10 * p(c)) / (n_l + 10), smoothed toward the global prior with 10 pseudo-counts. Language head unchanged from S7.
- Evaluation: nested grouped CV on folds b2ec71ce…dab. For each outer fold k: counts from the other four folds only; tau chosen from {0, .1, .2, .3, .4, .5} by the mean weighted score over inner folds j != k (inner counts from folds not in {k, j}); then fold k is scored. Control A: S7 as shipped (global prior, tau .2). Control B: the same nested procedure with the global prior (fair nested twin). Report weighted, both heads, per fold, per class, paired group bootstrap vs both controls, category F1 by true language, sensitivity without the rare-class and zu groups, and the number of test category changes vs S7.
- Promotion rule: gain over S7 >= +0.010 weighted with P >= 0.85, gain over control B in the same direction, and no dependence on the four rarest classes (gain must stay positive without their groups).

### S7L result: language-conditioned category logit adjustment REJECTED (Claude Code, 2026-12-19 ~04:30)
Script benchmark/cond_prior.py (as pre-registered), output benchmark/cond_prior.txt, predictions benchmark/cond_prior_oof.npz. CPU only.
| cand | total | lang | cat | per-fold totals |
|---|---|---|---|---|
| S7 shipped (global prior, tau .2, full-data counts) | .7042 | .7781 | .6550 | .764 .720 .624 .727 .534 |
| B: nested twin, global prior (taus .2 .1 .1 .2 .2) | .6937 | .7781 | .6375 | .764 .708 .612 .727 .534 |
| S7L: nested, conditional prior (taus .2 .1 .1 .1 .1) | .6988 | .7781 | .6460 | .755 .708 .613 .723 .547 |
- Paired group bootstrap: S7L - S7 -.0068 [-.0275, +.0113] P .306; S7L - B +.0046 [-.0051, +.0154] P .763. 49 category changes vs S7.
- Category F1 by true language S7 -> S7L: ar .669 -> .657, en .460 -> .397, fr .441 -> .517. Gains in French are offset by losses in English. Without the 29 rarest-class groups -.0042; without zu groups -.0054.
- Decision: fails every part of the pre-registered rule. Keep S7's global prior. Side finding: the fair nested twin of S7's category tau scores category .6375 vs .6550 in-sample (and .6160 untuned), so about half of S7's recorded category gain is selection optimism; the nested S7 total stays near .69.
- Category hypotheses tested since S7 (pooling, conditional prior) both failed. The remaining category errors (education sink) are not fixed by post-hoc priors; a future gain likely needs a model change aimed at entertainment/science/news vs education separation, which needs GPU and fresh validation.

### External language smoke test (Codex)

The user confirmed approval for evaluation-only FLEURS audio. Kept the dataset in benchmark/external_fleurs, separate from competition training and packages. Used 12 test recordings per language and one deterministic 10 dB noise copy per recording. Both frozen predictors matched all 120 input IDs and had zero fallbacks.

Language macro-F1 for original and noisy recordings: S5 .3036 / .3299, S7c .3036 / .3908. Both had zero Zulu recall in both conditions. S7c recognized 2/12 Spanish noise copies, while S5 recognized none. No topic labels exist for the contest taxonomy, so the results are a language diagnostic only. No tuning, model changes, or submission.

[Protocol and source](benchmark/external_fleurs/README.md) · [Provenance](benchmark/external_fleurs/manifest.csv) · [Scores and confusion matrices](benchmark/external_fleurs/scores.json)

### Pre-registration: Track B auxiliary education-separation head (milaux), written before any run, 2026-12-19 ~04:40
- Target error (benchmark/s7_confusion.txt): entertainment -> education 42 (21 groups), science_technology -> education 34 (21 groups), news_politics -> education 29 (4 groups).
- Change: trackb/trackb_aux.py = trackb.py plus a training-only linear head on the pooled clip vector u (768 -> 4) with classes education, entertainment, science_technology, news_politics, trained with cross-entropy (label smoothing .05) on batch clips whose label is one of those four, weight 0.25 (fixed, not tuned) added to the existing loss. The aux layer is created last so every other parameter gets the same init as mil_*_42; it is dropped from the saved weights, so inference is the plain MIL model. Same folds b2ec71ce…dab, crops (T 500, K 4, B 8), 6000 steps, augmentation, sampler, seed 42. Keys milaux_<fold>_42.
- Measures: (1) truth entertainment/science/news predicted as education, alone (milaux_42 vs mil_42) and in the blend (vs S7c); education recall in both; (2) alone category macro-F1 per fold; (3) fixed blend: S7c with the seed-42 Track B member replaced, tb_x3' = mean(ls(milaux_42), ls(mil_44), ls(mil_45)), cat = mean(dsp_aug12, tb_x3', tb_abs2) - 0.2 * log global prior, language fixed to the S7 path; compare with S7c (= S7 predictions) by weighted OOF and paired group bootstrap, per fold, and without the rarest-class groups.
- Promotion rule: +0.010 weighted, P >= 0.85, and the gain stays positive without the 29 rarest-class groups and across folds (no single fold carrying it). Otherwise S7c stays the candidate and S5 the fallback.

### Private Kaggle notebook check of S7c: BLOCKED on GPU access; CUDA-only predictor found (Claude Code, 2026-12-19 04:35-04:55)
- Private dataset runnerduckk/nt-s7c-bundle-check (created with the user's configured Kaggle CLI 2.2.5, private by default): bundle_s7c.zip.bin (exact bytes of submission_02/bundle_s7c.zip, renamed so Kaggle does not extract it), sub_blend3_tau.csv, e2e_half.csv. Staging folder submission_02/kaggle_s7c_check/.
- Private notebook runnerduckk/nt-s7c-private-check (script submission_02/kaggle_s7c_kernel/s7c_check.py, internet off, competition data + the dataset). It hashes the bundle, extracts it, runs predict.sh on the full test.csv and on e2e_half.csv, and compares with the reference CSV.
  - v1 (04:41): my harness called nvidia-smi, which did not exist; error in the harness, not the bundle.
  - v2 (04:46, machine_shape NvidiaTeslaT4 requested): the session ran on a CPU-only image (torch 2.11.0+cpu, cuda available False). Bundle sha256 c4ddb6a1f1dff58888bcc1ff3510e9a27f55ddd5dcc72f108025c3644cf1e7ba verified on Kaggle (132 files, 92 weights; numpy 2.1.3, scipy 1.16.3, pandas 2.3.3, sklearn 1.6.1, soundfile 0.14.0, safetensors 0.8.0 all import). predict.sh then exits 1 in 10.6 s (full) and 3.9 s (half): `AssertionError: Torch not compiled with CUDA enabled` at code/submission_02/infer.py:46. Logs and result json in submission_02/kaggle_s7c_output/v2/.
- Cause: the notebook settings say GPU needs phone verification on the runner-duckk account ("Want more power? Access GPU/TPU at no cost ... Get phone verified"). Claude cannot do that step.
- Finding for Codex: S7/S7c inference is CUDA-only (infer.py and trackb/test_logits.py hard-code device 'cuda' and bf16 autocast). On a machine without CUDA the bundle fails outright. Kaggle's T4/P100 also lack native bf16, so GPU parity there is untested. A CPU/fp16 fallback would be a new candidate (new hash, needs its own parity run). S5 uses the same inference path, so it carries the same risk.
- Status: private-notebook prediction parity NOT obtained. Local parity on the RTX 3070 remains the only parity evidence (full byte-identical, half 0 mismatches). Nothing submitted.

### Aux education-separation head (milaux) result: REJECTED (Claude Code, 2026-12-19 04:28-05:05)
- Runs: `PYTHONHASHSEED=0 python -u trackb/trackb_aux.py <fold> 42`, folds 0-4, all exit 0, 358/358/336/362/408 s (1822 s), log trackb/trackb_aux.log (0 error lines), 2,568,087 training params (base 2,565,011 + aux 3,076; aux dropped from saved weights). Outputs trackb/milaux_<fold>_42.*. Scored as pre-registered: benchmark/score_milaux.py, output benchmark/score_milaux.txt (S7c reconstruction from mil 42/44/45 verified equal to tb_x3).
- Target error, clips of entertainment/science_technology/news_politics predicted as education: alone mil_42 112 vs milaux_42 111 (40/44/28 vs 40/44/27); in the blend S7c 105 vs 104. Education recall alone .9406 -> .9346, blend .9685 -> .9673. The auxiliary head did not reduce the sink.
- Category macro-F1 alone: .4862 -> .4588 (folds .499/.455/.427/.485/.382 -> .465/.384/.439/.625/.350; worse in 3 of 5).
- Fixed blend vs S7c: .7000 vs .7042 weighted (category .6479 vs .6550), paired group bootstrap -.0043 [-.0082, -.0010] P(gain) .013, 29 category changes, without the rarest-class groups -.0038, lower in 4 of 5 folds.
- Decision: fails the gate. S7c stays the candidate, S5 the fallback. Three category ideas since S7 (pooling, conditional prior, aux head) all failed; the education sink appears to reflect acoustically similar lecture-style speech rather than a head or prior problem.

### Decision: Kaggle private-notebook parity skipped (user, 2026-12-19 ~05:10)
The user chose to skip the Kaggle GPU parity check rather than phone-verify the runner-duckk account. Parity evidence for S7c stays local only: RTX 3070, full test CSV byte-identical and the 707-clip shuffled half with 0 mismatches. The Kaggle run confirmed the bundle hash (c4ddb6a1…e7ba) and dependency imports. The CUDA-only inference risk (S7c and S5 alike) is recorded above and remains open. S7c is the recommended candidate and S5 the fallback; submissions stay on hold until the user authorizes one.

### Freeze (user decision, 2026-12-19 ~05:15)
- Aux education-head experiment closed (rejected above). No new Noisy Tongues training before the reported ~12:30 close.
- Frozen candidate S7c: submission_02/bundle_s7c.zip sha256 c4ddb6a1f1dff58888bcc1ff3510e9a27f55ddd5dcc72f108025c3644cf1e7ba; its CSV is the existing submission_02/sub_blend3_tau.csv sha256 3fd6c8882350bdd582b0d7bdb73f0fcb8cf69dca61f3ef6812939c29842b8c89 (byte-identical to S7c's own full-test output). Submission description must carry the bundle SHA-256.
- Fallback S5 (public .58999, already submitted): submission_02/bundle_blend12x3.zip sha256 e263af8a670d5e9a91155e54b4f6aadf0f3e17c0b25ab180bb876623385188ca, CSV submission_02/sub_blend12x3.csv sha256 656bc32392bf3c8b9ac146ad52604d856dad798dde8dd1ddb560597b998622ec.
- All four files set read-only. Submissions on hold until the user explicitly authorizes one.

### Submission S7c (user-authorized, exactly one; Claude Code, 2026-12-19 05:09 local)
- Pre-checks: header `Id,language,categories`, 1414 rows, 1414 unique ids equal to test.csv, no nulls; CSV sha256 3fd6c8882350bdd582b0d7bdb73f0fcb8cf69dca61f3ef6812939c29842b8c89; bundle submission_02/bundle_s7c.zip sha256 c4ddb6a1f1dff58888bcc1ff3510e9a27f55ddd5dcc72f108025c3644cf1e7ba (matches). Kaggle GPU parity skipped by the user.
- Command: `kaggle competitions submit -c hack-train-the-case-of-the-noisy-tongues-v2 -f submission_02/sub_blend3_tau.csv -m "S7c sha256 c4ddb6a1f1dff58888bcc1ff3510e9a27f55ddd5dcc72f108025c3644cf1e7ba"` (description includes the bundle SHA-256 per rule 9, user-approved wording).
- Submission ref 60092626, Kaggle timestamp 2026-12-19 04:09:34.613 UTC (05:09:34 local), status SubmissionStatus.COMPLETE, public score **0.59054**. CLI reported "4 submissions remaining today".
- Reading: S7c public 0.59054 vs S5 0.58999 (+0.00055). The OOF gap (S7 in-sample .7042, nested about .69, vs S5 .6092) did not transfer. This matches the phase 1 audit: the language tau gain rested on three OOF zu clips and does not change test zu predictions, and the category tau gain rested on a few comedy clips. Public minus OOF for S7c is about -0.10 to -0.11, versus -0.019 for S5.
- S5 not resubmitted; it stays the fallback. No further submission sent.
- Submission balance (Challenge 4): 4 of the 5 remaining slots left after S7c (Kaggle CLI also reported 4 remaining today).

### NT8 target update and head-gap math (user, 2026-12-19 ~05:20)
- NT8 public target: at least 0.75000, first place (0.77700) as the goal. A 0.75 local score alone cannot justify a slot. S5 stays the fallback; no submission without explicit approval.
- Head-gap planning math (benchmark/head_gap.py, output benchmark/head_gap.txt; total = 0.4 L + 0.6 C):
  - From S7c grouped OOF (L .7781, C .6550, in-sample): 0.75 needs category alone .7313 (+.0763) or language alone .8925 (+.1144); beating 0.777 needs category .7763 (+.1213) or language .9600 (+.1819). With the nested category estimate (.6375): +.0938 / +.1407 and +.1388 / +.2082.
  - Public scale from S7c 0.59054 (head split unknown): 0.75 needs +.1595 weighted, i.e. category alone +.2658 F1 or language alone +.3987 F1; beating 0.777 needs +.1865, i.e. category alone +.3108 or language alone +.4662.
  - OOF-to-public shortfall: S7c -.1137 (OOF .7042 vs .59054), S5 -.0192. Codex's FLEURS smoke test (language macro-F1 .30-.39, zero Zulu recall) points to language generalising badly to new sources, so the public language head is probably far below the .778 OOF.

### Pre-registration: NT8 whole-clip category screen (written before any training, 2026-12-19 ~05:35)
- Spec: CLAUDE_NEXT_PHASE.md, "Active run - NT8 whole-clip category screen". Code nt8/nt8.py (category-only CNN 32/64/96/128 + BiGRU 64x2 over ordered 4 s windows at 2 s stride, 261,292 params; seed 42, AdamW 1e-3 wd .01, B 8 clips, 200 warmup + cosine, 2000 updates, CE; category -> group -> clip uniform sampling; up to 16 evenly spaced training windows; training-only gain +-3 dB and linear EQ tilt +-3 dB; clean held-out, all windows, final checkpoint). Folds grouped_01/folds.csv (sha verified in code). Windows per clip 4-44 (median 37). One CNN conv per block (the spec's "3x3 convolutions" read as one per block).
- Screen: folds 0 and 4, seed 42. The 60-minute cap starts at the first training launch and covers both fits and held-out inference (shell `timeout 3600`); an interrupted screen is inconclusive.
- Comparisons on identical held-out IDs, language fixed to the S7c path: (1) NT8 alone vs mil_42 alone; (2) fixed blend = S7c with only the seed-42 Track B log-probabilities replaced by NT8 log-softmax (tb = mean(ls(nt8), ls(mil_44), ls(mil_45)); cat = mean(dsp_aug12, tb, tb_abs2) - 0.2 log prior) vs S7c. Report weighted score and category macro-F1 per fold and pooled over folds 0+4, education false positives from entertainment / science_technology / news_politics, and the sensitivity slice without the 29 rare-category groups (category macro-F1 over labels present in remaining truth, same labels for both).
- Advance to folds 1-3 only if: weighted score improves on fold 0 and on fold 4, pooled gain >= +0.010, and the shared-label category gain on the sensitivity slice is positive. Otherwise stop and keep S7c / S5.

### NT8 whole-clip category screen result: FAILS the gate, stopped after folds 0 and 4 (Claude Code, 2026-12-19 05:24-05:35)
- Runs: `PYTHONHASHSEED=0 python -u nt8/nt8.py <fold> 42` for folds 0 and 4 under `timeout 3600`; fold 0 251 s, fold 4 228 s, screen total 8 min 0 s (05:24:26-05:32:26) including held-out inference, well inside the 60-minute cap. Log nt8/screen.log (0 error/warning lines). Outputs nt8/nt8_{0,4}_42.{safetensors,npz,json}, 261,292 params. Scorer benchmark/score_nt8.py, output benchmark/score_nt8.txt (S7c reconstruction assert passed).
- NT8 alone (S7c language, 1245 held-out clips): category macro-F1 .2115 vs mil_42 .4291 (fold 0 .2414 vs .4989, fold 4 .1857 vs .3815); weighted .4672 vs .5978. It sends fewer clips to education (23 vs 45 from the three source classes) but education recall falls to .6375.
- Fixed blend (NT8 replaces mil_42 log-probs) vs S7c: weighted .6791 vs .6737 pooled (+.0054); fold 0 +.0038, fold 4 -.0030; category .5646 vs .5557; 15 category changes; paired group bootstrap on screen-fold groups +.0037 [-.0094, +.0228], P(gain) .662. Sensitivity without the 29 rare-category groups (8 labels present): category macro-F1 .6875 -> .6735 (-.0140). Education false positives from the three classes 44 -> 43.
- Decision: fails all three advance conditions (fold 4 down, pooled < +.010, sensitivity negative). Folds 1-3 not run. S7c stays the submitted candidate and S5 the fallback. Fourth category idea in a row with no gain.

### Pre-registration: independent language test, language-primary Track B (milang), written before any training, 2026-12-19 ~05:40
- Why: category alone would need +.27 public category F1 to reach 0.75, and four category ideas since S7 have failed, so this tests one independent language change as the user asked. Diagnosis (grouped OOF, S7c language path): per-language F1 ar .944, en .930, es .364, fr .902, zu .750; es 9 clips in 6 groups, zu 5 clips in 4 groups. S7c test predictions: ar 844, en 389, fr 175, zu 5, es 1. Track B currently samples by category (sqrt-inverse) with language as a 0.25 auxiliary loss, so it rarely sees es/zu clips.
- Model: trackb/trackb_lang.py = trackb.py with only two changes: sample clips uniformly by language, then proxy group within language, then clip; loss 0.75 language CE + 0.25 category CE. Same architecture, crops (T 500, K 4, B 8), augmentation, 6000 steps, optimizer, folds (grouped_01 sha verified in code), seed 42. Outputs trackb/milang_<fold>_42.*. All 5 folds (~30 min).
- Combined model, fixed before scoring: language = argmax(mean(log_softmax(lang_stack), log_softmax(milang language logits)) - 0.2 log prior_language) (same tau as S7c, not retuned); category frozen to S7c. Compare with S7c on all 3113 held-out clips (held-out source groups).
- Also report milang alone (raw argmax and with tau 0.2), per-language F1, es/zu confusion, and test-agnostic counts only from OOF.
- Promote only if: pooled weighted gain >= +0.010, paired group bootstrap P(gain) >= 0.85, gain >= 0 in at least 4 of 5 folds, gain stays positive when each es/zu group is dropped in turn, and the gain on clips outside all es/zu groups is >= -0.002 (no damage to ar/en/fr). An OOF pass is evidence for a candidate, not a public forecast; any submission still needs explicit user approval. S5 stays the fallback.

### Train-only balanced-test check (peer review point 1 from the "Model comparison benchmarking approach" session; Claude Code, 2026-12-19 ~05:50)
- benchmark/balanced_check.py -> benchmark/balanced_check.txt. Re-scored S2-S7c OOF with clip weights making every class count equally and every proxy group equal within its class (per-head, category-only, and language-only balance), using weighted union-of-labels macro-F1.
- The tau ranking does not flip. Under every balanced weighting S7c beats S5 by more than on natural OOF: S7c - S5 = +.0950 natural, +.1399 per-head balanced, +.1257 category-balanced, +.1228 language-balanced, while public shows +.0006. All four weightings rank S2 < S3 < S4 < S5 < S7c like public (Spearman 1.0). Balanced weighting lowers the OOF level (mean OOF-public gap -.03 to -.06 vs +.05 natural) but does not explain why tau's gain did not transfer.
- Direct test-side check: S5 -> S7c changed only 19 of 1414 test language predictions (ar->en 6, ar->fr 8, en->fr 5; es and zu identical, 1 and 5) and 51 category predictions. The OOF tau gain came from rare-class clips (3 zu, a few comedy) whose test counterparts were not flipped, so on test tau only moved borderline ar/en/fr and common-category clips. Conclusion: the non-transfer comes from the OOF gain resting on a handful of rare clips, not from a train/test balance shift.

### Pre-registration: source-invariance screen for Track B (srcA/B/C), written before any pilot result (Claude Code, 2026-12-19 ~06:10)
- User request: test whether the category encoder learns source identity, with per-clip CMVN and a gradient-reversal group head. No ASR, no threshold sweep, no ordered-window rerun, no submission.
- Frozen: grouped_01/folds.csv (sha b2ec71ce…5dab), seed 42, S7c language path, scoring code. Clip count: folds.csv has 3,113 of 3,116 train.csv rows; excluded train_1443, train_2005, train_2088 (fr/education, silent, peak ~2e-34; see "Silent clips" above).
- Caveat recorded before results: proxy groups are average-linkage clusters of mean and 20th-percentile log-mel fingerprints within identical language/category pairs (all 600 groups label-pure). Error clustering by group is therefore partly built in, and CMVN removes much of the fingerprint the groups were clustered on.
- Group sizes (600 groups): 305 singletons, 85 of size 2, 78 of 3-4, 66 of 5-9, 32 of 10-19, 25 of 20-49, 9 of 50+ (max 140). Per pilot fold: 480 training groups, 237 with >= 2 clips covering 2,247 of 2,490 training clips; largest group 4.3% (fold 0) / 5.6% (fold 4).
- Code trackb/trackb_src.py (network from milnet.py, verbatim copy of trackb.py). A = trackb.py logic unchanged under a new key; B = A with per-clip CMVN (mean and std per mel bin over all frames of all crops of the clip) replacing the per-crop 0.9-mean front end; C = B + head Linear(768,128)-ReLU-Linear(128,237) on the clip vector through gradient reversal, groups with >= 2 training clips (others ignored), lambda 0 for steps 0-2000, linear ramp to 0.1 by step 3000, 0.1 after; head dropped at inference. Same seeds, batches, crops, noise and augmentation across A/B/C (head initialised under a forked RNG). 6000 steps each.
- Pilot folds 0 and 4, chosen now: same pair as the NT8 screen, and fold 4 is the weakest fold for S7. Order A0 B0 C0 A4 B4 C4, sequential on the RTX 3070 after milang finishes.
- Baselines: mil_42 (existing, fold 0 and 4) and A (re-run, run-to-run noise). Primary metric: held-out category macro-F1 from raw argmax, no prior or tau (the S7c tau was tuned on these predictions and is not used as evidence). Also per-class average precision (one-vs-rest softmax), paired per fold, for news_politics, nonprofits_activism, sports, howto_style, entertainment; travel_events and comedy reported separately (n 4 and 6 in total). Group-identity probe: logistic regression on frozen clip embeddings of a fixed 800-clip training sample, groups with >= 4 clips in the sample, 2-fold stratified; plus the C head's training-batch group accuracy.
- Pilot rules: stop C unless C beats B on both pilot folds and does not clearly hurt the priority topics (mean AP change over the five priority topics not below -0.02). Whichever of B or C beats A on both folds goes to all 5 folds. Advance to packaging only if it gains >= +0.010 pooled category macro-F1 over the matched control and improves >= 4 of 5 folds; then one fixed blend (the candidate's log-softmax replacing mil_42 in S7c's Track B mean, language untouched, tau unchanged) against S7c. Screening gate only, not a public forecast.

### Language-primary Track B (milang) result: REJECTED (Claude Code, 2026-12-19 05:33-06:12)
- Runs: `PYTHONHASHSEED=0 python -u trackb/trackb_lang.py <fold> 42`, folds 0-4, all exit 0, 377/416/498/473/477 s (2241 s), log trackb/trackb_lang.log (0 error lines), 2,565,011 params. Outputs trackb/milang_<fold>_42.*. Scorer benchmark/score_milang.py, output benchmark/score_milang.txt.
- Language alone (grouped OOF): S7c path .7781 (es .364, zu .750); milang raw .7151; milang with tau .7471 (es .462, zu .545); pre-registered combination .7583 (ar .950, en .935, es .333, fr .906, zu .667). Language-balanced sampling slightly helped ar/en/fr in the combination but lost one Zulu clip and one Spanish clip; zu predictions 3 -> 4, es 2 -> 3, with more false es/zu.
- Weighted with category frozen to S7c: .6963 vs .7042 (-.0079); folds -.0267/+.0011/+.0045/-.0005/+.0012 (3/5 >= 0); paired group bootstrap -.0100 [-.0364, +.0019] P(gain) .170; 137 language changes; drop-one es/zu group gains all negative (-.0073 to -.0126). Outside all es/zu groups the gain is -.1471: there any false es/zu prediction adds an es/zu label with F1 0 to the union, which shows how hard that metric punishes spurious rare-language predictions.
- Decision: fails every condition. The S7c language path stays. With 9 es and 5 zu training clips, upweighting them in sampling memorises their sources rather than the language.
- NT8 screen head scores and needs (screen folds 0+4, 1245 clips, language fixed at .8507): S7c category .5557 (total .6737), NT8 blend category .5646 (total .6791). With language at .8507, 0.75 needs category .6829 (+.1272 from S7c, +.1183 from NT8 blend); beating 0.777 needs .7279 (+.1722 / +.1633). Language alone cannot reach either: with NT8-blend category .5646 it would need language 1.028 for 0.75 and 1.096 for 0.777 (S7c category .5557: 1.042 / 1.105). Both heads must improve.

### Addendum to the source-invariance pre-registration (user instructions ~06:15; written before any pilot result)
- Official metric added to benchmark/score_src.py: bench.macro_f1_multilabel (pipe-separated multilabel, union of true and predicted labels), with two decoders fixed now and applied to every arm: D0 one label by argmax; D1 the S7c rule argmax(log_softmax - 0.2 log training-fold prior). Train truth is single-label, so D0 equals the raw argmax diagnostic. No cutoff is tuned on the pilot folds. Also reported: the fixed blend (candidate log-softmax replaces mil_42 inside S7c's Track B mean; S7c language, decoder and bundle prior untouched).
- Decision rule as given by the user: C advances to folds 1-3 if it beats B on both pilot folds and clears the AP/F1 gates; B advances instead if it is the clear winner. Neither: stop the source-adversary route. Proxy groups are treated as log-mel clusters, not sources; the group probe is diagnostic only.
- Fallback, pre-registered now: trackb/trackb_con.py. Fine-tune from srcA_<fold>_42 for 2000 steps (peak lr 3e-4, cosine, 100 warm-up). E0 = continuation control; E1 = E0 + supervised-contrastive loss (weight 0.1, temperature 0.1, projection 768-256-128 dropped at inference). Each step: one language from {ar, en, fr}, up to 4 distinct topics with >= 2 training-fold proxy groups, two clips per topic from two different groups; positive = same topic across groups, negatives = different topic, same language. es and zu skipped (at most 2 eligible topics per fold). Eligible topics per pilot fold: ar 12, en 6, fr 6. Both arms forward the same 8 main + 8 pair clips (identical batches and BatchNorm updates); only E1 adds the term. Compared with E0 (matched) and A on folds 0 and 4 with the same gates: E1 beats E0 on both folds (D0) and mean priority-topic AP change not below -0.02.
- CUDA replay harness prepared, not run: submission_03/replay.sh (full, shuffled seed 7, half seed 42 in a separate directory; compares by Id with a reference CSV). Packaging a src/con candidate also needs a test-logit path with the matching front end. Nothing is submit-ready before replay passes on CUDA.

### S7c CPU/FP32 inference fallback (Codex, 2026-12-19)

- Built `submission_02/bundle_s7c_cpu_fp32.zip` with SHA-256 `ebf8ac2af3a15e474aba8764de263174032a4164d816fada0a39951e1310b991`. Verified the original S7c archive SHA-256 and compared archive contents byte for byte. All 92 safetensors, training code, and blend and prior settings match S7c. Training still requires CUDA.
- Both neural inference stages use native CUDA BF16 when available, CUDA FP32 with TF32 disabled on other CUDA devices, and CPU FP32 otherwise. `S7C_DEVICE=cpu` forces CPU. The CPU checks used four PyTorch compute threads.
- Ran the exact `predict.sh` entry point with CUDA hidden on 24 randomly sampled test clips and on 12 of those clips in shuffled order. Both outputs matched the frozen CSV by ID. The overlap between the two CPU runs had zero language and category mismatches. Runtime was 282 s and 160 s.
- Forced CPU for 12 clips selected by the smallest winning-logit margins in frozen S7c, using a data directory containing only those files. First verified that the saved reference logits reproduced the full frozen CSV. The 12 CPU outputs matched the frozen labels in 164 s. The three logs show zero silent-clip fallbacks and no errors or warnings. Inputs, outputs, logs, and parity counts are in `submission_02/e2e_s7c_cpu_fp32/`.
- Parity passed on sampled CPU clips. Full 1,414-row and 707-row CPU parity and CUDA FP32 parity remain unverified. The 24-row runtime projects roughly 4.6 hours for the full CPU pass alone. Keep the original S7c at 0.59054 as the submitted candidate and S5 as the fallback. The portable archive stays local.


### Source-invariance pilot result: neither B nor C passes; route stopped (Claude Code, 2026-12-19 06:11-06:50)
- Runs `PYTHONHASHSEED=0 python -u trackb/trackb_src.py <A|B|C> <fold> 42`, folds 0 and 4, all exit 0, 0 error/warning lines, 347-434 s each (log trackb/src_pilot.log). Scorer `python benchmark/score_src.py 0 4`, full output benchmark/score_src_pilot.txt.
- A reproduces mil_42 bit-exactly on both folds (same logits, F1 .4989 / .3815): the Track B path is deterministic, so arm differences are not GPU noise (seed noise is still unmeasured).
- Category macro-F1, D0 argmax (official multilabel scorer, identical to raw argmax here): A .4989 / .3815, B .5250 / .4622, C .5177 / .4138 (folds 0 / 4). B-A +.026 / +.081, pooled +.066, group bootstrap [-.026, +.143] P .86. C-B -.007 / -.048, P .07.
- D1 (S7c rule, training-fold prior): A .5600 / .3804, B .5265 / .4413, C .5573 / .3920. B loses on fold 0.
- Fixed blend (candidate replaces mil_42 inside S7c, language untouched), category: A .6467 / .4222, B .6470 / .4219, C .6548 / .4085. No gain for B in the blend.
- Priority-topic AP, mean change: B-A +.028 (fold 0), -.026 (fold 4: news -.083, nonprofits -.110, entertainment -.076); C-B -.018 / -.004. Most of B's argmax gain comes from howto_style (AP .06 -> .27 fold 0, F1 0 -> .40 fold 4) and travel_events (F1 0 -> .67 on fold 0, 1-2 clips), i.e. tiny-support flips.
- Group probe (diagnostic only; groups are log-mel clusters): logistic-regression group accuracy on frozen embeddings A .68 / .69, B .58 / .60, C .56 / .56 (majority .07 / .08). C's own head kept rising under reversal (.23 at step 2000 to .34 / .32 at 6000), so lambda 0.1 did not remove the cluster information.
- Decision (by the pre-registered and user-stated rules): C fails (loses to B on both folds). B beats A on D0 on both folds, but fails the AP gate on fold 4 (-.026 < -.02), loses on D1 fold 0 and adds nothing in the blend, so it is not a clear winner. Source-adversary route stopped. B's argmax gain is recorded as an unconfirmed lead (tiny-class flips). Fallback contrastive fine-tune (E0/E1) started 06:50 on folds 0 and 4, log trackb/con_pilot.log.

### S7c-safe: device-fallback copy of S7c (user-requested, Claude Code, 2026-12-19 06:15-07:05). Not submitted
- Why: S7c/S5 inference hard-codes CUDA and bf16 autocast; the private Kaggle run on a CPU-only image exited 1 (`Torch not compiled with CUDA enabled`). The peer session flagged this as a disqualification risk if organisers rerun on CPU or an older GPU.
- Build: submission_02/bundle_s7c_safe/ (copy of bundle_s7c; S7c archive, directory and CSV untouched). Changes, CRLF endings kept: code/submission_02/infer.py and code/trackb/test_logits.py pick CUDA only when a device initialises (torch.cuda.is_available, device_count > 0, a real allocation; any error falls back to CPU) and use bf16 autocast only when `is_bf16_supported(including_emulation=False)`, else fp32; each prints its device and autocast mode. README.md gains one line describing the fallback. Nothing else changed. A first version failed on this machine with an empty CUDA_VISIBLE_DEVICES (is_available stayed True and the bf16 probe raised "Invalid device id"); the probe was hardened before any parity run counted.
- CPU check (CUDA hidden, fp32): 40 random test clips (submission_02/e2e_s7c_safe/cpu_subset40.csv, random_state 7) gave 0 language and 0 category mismatches against sub_blend3_tau.csv; exit 0, 670 s (~17 s per clip on this laptop CPU, so a full CPU run would take about 6-7 h here). Log e2e_s7c_safe/cpu_subset40.log.
- GPU parity (RTX 3070, cuda + bf16, shared with the peer session's training): full 1414 clips exit 0 in 1229 s, CSV byte-identical to sub_blend3_tau.csv; 707-clip shuffled half exit 0 in 675 s, order kept, 0 mismatches. Logs e2e_s7c_safe/full.log and half.log, 0 error/warning lines.
- Archive: submission_02/bundle_s7c_safe.zip, sha256 617a242a076055ab44cdd2b22c89518f167fa86e395e9ea4d0f34110b4195419, 715,214,156 bytes, 132 files with the same names as bundle_s7c.zip; only README.md, code/submission_02/infer.py and code/trackb/test_logits.py differ. Built by submission_02/make_safe_zip.py (same method as make_bundle.py) after removing the __pycache__ folders the parity runs had created. Zip and .sha256 set read-only.
- Status: its predictions equal the submitted S7c CSV, but the submitted description carries the S7c hash c4ddb6a1… Tying the safe bundle to a leaderboard entry would mean resubmitting the same CSV with the new SHA-256 (one slot). That is the user's decision; nothing submitted.

### Contrastive fallback result: E1 fails against its matched control (Claude Code, 2026-12-19 06:50-07:04)
- Runs `PYTHONHASHSEED=0 python -u trackb/trackb_con.py <E0|E1> <fold> 42`, folds 0 and 4, all exit 0, 0 error/warning lines, 183-210 s each (log trackb/con_pilot.log). Scorer output benchmark/score_con_pilot.txt. Eligible topics ar 12, en 6, fr 6 on both folds; the contrastive term fell in E1 (supcon 0.78 / 1.25 at step 2000 vs 1.90 / 1.49 untrained in E0), so the auxiliary objective was learned.
- D0 category macro-F1: E0 .4970 / .4256, E1 .4939 / .4086. E1-E0 -.003 / -.017, pooled -.005, P .32. D1: E0 .5578 / .3845, E1 .5319 / .3634 (E1 lower on both).
- Priority-topic AP mean change E1-E0: -.002 / +.003 (ranking unchanged). Blend category: E0 .6509 / .4164, E1 .6610 / .4283 (blend is not the gate; E1 loses its matched D0 and D1 comparisons).
- Decision: fails the pre-registered gate (does not beat E0 on either fold). Not advanced.
- Side observation, not pre-registered: E0 (2000 extra steps at low lr, no new loss) beats A by +.044 on fold 4 and -.002 on fold 0 (pooled +.022, P .92). Longer training is the only change with a fold-4 gain in this session; untested beyond two folds.
- Topics still failing in every arm: nonprofits_activism (fold 4 AP .14-.26), howto_style (AP <= .27, F1 0 in most arms), and news_politics on fold 4 except the E arms. No arm improved ranking (AP) consistently across both folds.
- State: no new candidate. S7c (public 0.59054) remains the submitted candidate, S5 the fallback. Nothing packaged, replayed or submitted.

### Submission S7c-safe (user-authorized, exactly one; Claude Code, 2026-12-19 08:00 local)
- Before sending: submission history checked after a conversation rewind (no resubmission existed; latest was S7c ref 60092626); hashes re-verified: bundle_s7c_safe.zip 617a242a076055ab44cdd2b22c89518f167fa86e395e9ea4d0f34110b4195419, sub_blend3_tau.csv 3fd6c888...8c89, bundle_s7c.zip c4ddb6a1... unchanged; CSV header Id,language,categories, 1414 unique IDs equal to test.csv, no nulls.
- Sent the same frozen CSV (submission_02/sub_blend3_tau.csv) with description "S7c-safe (same predictions as S7c ref 60092626; CPU/fp32 device-fallback bundle) sha256 617a242a076055ab44cdd2b22c89518f167fa86e395e9ea4d0f34110b4195419".
- Submission ref 60099032, Kaggle timestamp 2026-12-19 07:00:37 UTC (08:00:37 local), status SubmissionStatus.COMPLETE, public score 0.59054 (identical to S7c, as expected for an identical CSV).
- The user chose this bundle (617a242a..., full GPU byte parity, 707-clip half parity, 40-clip CPU parity) over Codex's separate bundle_s7c_cpu_fp32.zip (ebf8ac2a..., sampled CPU parity only), which stays local and unsubmitted.
- Submission balance (Challenge 4): 3 slots left (Kaggle CLI also reports 3 remaining today). S5 stays the fallback; no further submission sent.

### CPU-safe S7c bundle (Claude Code, 2026-12-19 07:05-08:00; not submitted, no delivery per user)
- submission_03/bundle_s7c_safe(.zip) sha256 126f2d818e18aeb293142a915f665ca60eb1534e2f16928840a013844185bab9, 133 files. Same 92 weight files as S7c (hashes identical, submission_03/w_orig.txt vs w_safe.txt); only change: code/device_policy.py used by code/submission_02/infer.py and code/trackb/test_logits.py (CUDA + bf16 when compute capability >= 8.0, else fp32 on CUDA or CPU; overrides NT_DEVICE, NT_PRECISION). README notes added.
- CUDA bf16 replay (`bash submission_03/replay.sh submission_03/bundle_s7c_safe submission_02/sub_blend3_tau.csv submission_03/replay_cuda_bf16`, 46 min): full 1414 / shuffled 1414 / half 707 (separate directory), 0 mismatches each, PASS; full CSV byte-identical to S7c's (sha256 3fd6c888…8c89).
- CPU fp32 on 40 random test clips (seed 3): 0 mismatches against S7c, 703 s (about 17.5 s per clip with the GPU replay running alongside; full test about 6-7 h on CPU).
- CUDA fp32 full-test check (stand-in for T4/CPU numerics; `NT_PRECISION=fp32 ... predict.sh`, 08:00-08:10): 1414 rows, 0 language and 0 category mismatches against S7c. Output submission_03/cuda_fp32/full.csv, log full.log. The fp32 path reproduces S7c's labels on the whole test set.

### Pre-registration: CLAUDE_S7C_SCORE_PLAN.md (Claude Code, 2026-12-19 ~08:15, written before any new result)
- Time: Kaggle CLI deadline 2026-12-19 11:00 UTC = 12:00 local (UTC+1, confirmed by Kaggle submission timestamps). At 08:06 local: 3 h 54 min left. Team rank 15 of 17 on the CLI listing. Packaging plus replay of any winner needs ~60 min, so screening must end by ~10:45 local. Another job (submission_03/bundle_s7c_safe replay, started 08:02, not mine) shares the GPU; left running.
- Item 1 (GPU): srcA_0/4_42 are byte-identical to mil_0/4_42 (same file sha, 80 tensors, held-out logits bit-equal), and Track B training is bit-deterministic (mil_0_42 replayed exactly earlier), so trackb/srcA_{1,2,3}_42.safetensors are byte copies of mil_{1,2,3}_42 rather than regenerated. Runs: `PYTHONHASHSEED=0 python -u trackb/trackb_con.py <E0|E1> <fold> 42` for folds 1, 2, 3 (order E0_1 E1_1 E0_2 E1_2 E0_3 E1_3), unchanged code. Primary endpoint: pooled weighted official score on folds 1-3 of the score_src.py fixed blend (candidate log-softmax replaces mil_42 in S7c's Track B mean; S7c language and bundle prior/tau untouched). E1 must beat both E0 and S7c pooled on 1-3 and beat S7c on >= 2 of 3 folds; otherwise E1 stops. Also reported: folds 0/4 (discovery), all five, standalone F1 (diagnostic), and a sensitivity rerun of all arms with training-fold priors in place of the global prior.
- Item 2 (CPU): scorer audit against the archived assembly path and saved OOF logits, as listed in the plan; any mismatch is flagged before more GPU time.
- Item 3 (CPU, independent of E1): new window-level DSP descriptors (2 s windows, 1 s stride, tail included; raw and floor-subtracted band energies, spectral flux, flatness, harmonicity, pause fraction; per-descriptor median, IQR, p90, mean absolute adjacent change), clean-only views for both arms, fold-local normalisation; matched compact residual MLP on existing DSP features vs DSP + new descriptors (same seeds, sampling, optimizer). Fixed blend for both arms: 0.75 x S7c category log-probs before prior adjustment + 0.25 x head log-probs, then the frozen S7c correction once; language frozen; all five folds. Details of the feature code and MLP are written into its own pre-registration line before its first score.
- Nomination gate (plan item 4): all-five pooled weighted gain >= +0.010 over S7c, paired group bootstrap P(gain > 0) >= 0.85 over 1000 draws, >= 4 of 5 folds improve, gain positive without the 29 rare-category groups; fixed-label sensitivity reported beside union scoring. If both pass, prefer the larger worst-fold gain. No public score claim; no submission without explicit approval.
- Item 3 details, fixed before any score (Claude Code, 08:11): features dspwin/dspwin.py (per clip, original audio, unit std; 2 s windows at 1 s stride with tail; per window 8 raw log band energies (8 log-spaced bands 60 Hz-8 kHz), 8 floor-subtracted band energies (window power minus 1.5 x clip 20th-percentile frame power, floored at 10%), spectral flux, flatness, harmonicity (best normalised autocorrelation over 2.5-20 ms lags on frames above the clip's median energy), pause fraction (frames > 10 dB below the clip's 90th-percentile energy); pooled per descriptor by median, IQR, p90 and mean absolute adjacent-window change; 80 features; per-clip deterministic). Heads dspwin/fit_score.py: arms DSP (aug_dsp/features.npz view 0, the clean 436-dim descriptor) and DSPW (DSP + 80 new); identical fold-local standardisation (clip +-6), residual MLP (d->256, two LayerNorm-GELU-Dropout .3-Linear residual blocks, LayerNorm-GELU-Linear ->12), seeds 42/43/44 averaged in log-probability, AdamW 1e-3 wd 1e-2, batch 128, 1500 steps, 100 warm-up + cosine, category sqrt-inverse sampling, CE with smoothing .05, clean views only, CPU deterministic; fold-local scaler and weights saved as dspwin/<arm>_<fold>_<seed>.safetensors. Fixed blend for both arms: argmax(0.75 x S7c mean category log-prob + 0.25 x head log-prob - 0.2 x log prior), language frozen, all five folds. DSPW must beat the DSP-control blend and pass the item-4 gate against S7c.
- Item 1 scorer benchmark/score_con_full.py written before the fold 1-3 runs finished; item 2 audit (benchmark/audit_scorer.py) ran first and is reported separately.

### Item 2 result: scorer audit (Claude Code, 2026-12-19 ~08:09; benchmark/audit_scorer.py -> benchmark/audit_scorer.txt, CPU, training OOF only)
- No scorer mismatch. Category and language label order in bench.py equal assemble.py; 3113 rows, 3113 unique IDs, folds 623/622/623/623/622, 600 groups, 0 groups split across folds; bundle_s7c priors equal the priors bench uses. The union-of-labels metric equals sklearn macro-F1 over union labels (lang .778091, cat .655019). S7c reproduces at .7042 (lang .7781, cat .6550).
- Seed averaging: assemble.py takes log-softmax of the mean raw logits across seeds; bench takes the mean of per-seed log-softmax. Applied to OOF the assembly style changes 0 predictions (.7042 both). The deployed path also averages the five fold models per seed and uses full-data DSP and fold-mean stackers, which OOF cannot reproduce.
- Identical rows: S5 .6092, S6 .6204, S6+lang tau .6808, S6+cat tau .6438, S7c .7042. Pooled minus mean-of-fold scores: S5 +.016, S7c +.031 (rare labels absent from single folds inflate pooled union scores).
- S7c vs S5 decomposition: language 37 changes (19 corrections in 16 groups, 14 regressions in 11 groups; fr false positives 19 -> 32, ar 120 -> 105); category 131 changes (43 corrections in 35 groups, 31 regressions in 24 groups; entertainment false positives 51 -> 66, nonprofits 21 -> 32, sports 5 -> 11, education 159 -> 139, science 71 -> 51). Per-label contribution to the +.0950: zu +.0600 (3 clips), comedy +.0312 (4 clips), howto +.0065, nonprofits +.0023, autos -.0054, travel -.0028, everything else under +.001.
- Removing all 39 rare-category and es/zu groups: S7c - S5 = -.0231. Drop-one rare group: +.0883 to +.1151. The whole OOF advantage of S7c over S5 comes from about 7 rare clips; on the remaining clips S7c is worse, consistent with public +.0006.
- Ranking vs decision (S7c blend, per fold AP/F1): education, science and people_blogs rank well everywhere. Classes with usable ranking but weak F1 in some folds: entertainment (AP .47-.84, F1 .29-.69), news_politics (AP .39-.89, F1 .22-.74; fold 2 AP .39), nonprofits (AP .35-.62), sports (fold 2 AP .24). Rare classes (autos, comedy, film, travel) rank perfectly in some folds and near zero in others (single clips).
- Flag for the screens below: OOF gains that rest on rare-label F1 do not transfer, so item-4 results are reported with and without the rare groups and with fixed-label scoring.

### Item 3 result: window-level DSP descriptors (DSPW) FAIL the gate (Claude Code, 2026-12-19 08:09-08:19)
- Extraction `python -I -u dspwin/dspwin.py`: 3113 x 80, 0 failures, 142 s, log dspwin/extract.log, output dspwin/train_feats.npz. Fits and scoring `python -I -u dspwin/fit_score.py` (CPU, 384 s), output dspwin/fit_score.txt, OOF dspwin/oof_{dsp,dspw}.npz, 30 fold-local safetensors (scaler + weights) in dspwin/.
- Heads alone (S7c language): DSP .5435 category, DSPW .5128 (the extra 80 features made the standalone head worse).
- Fixed blends (0.75 S7c + 0.25 head, then the frozen correction): S7c .7042; DSP-control blend .6939 (folds .7660/.6907/.6107/.7239/.5219); DSPW blend .6939 (.7562/.6868/.6270/.7252/.5202). False education predictions 139 / 136 / 133.
- DSPW blend - S7c: -.0103 pooled, 1/5 folds up, bootstrap -.0112 [-.0269, -.0006] P .040, without the 29 rare groups -.0021, fixed-label category F1 without rare groups -.0047. FAIL.
- DSPW - DSP control (matched): +.0000 pooled, 2/5 folds up, P .491; without rare groups +.0261, fixed-label +.0048. Pooled AP DSPW vs S7c: news .600 vs .593, entertainment .685 vs .669, nonprofits .424 vs .409, sports .525 vs .532, howto .378 vs .344. A small ranking signal on common topics, but adding any 25% MLP head to the S7c blend costs about .010, so neither arm is a candidate.
- Decision: stop item 3. Not packaged.

### Item 1 result: E1 (contrastive fine-tune) STOPPED on folds 1-3; fails the item-4 gate (Claude Code, 2026-12-19 08:07-08:27)
- Runs `PYTHONHASHSEED=0 python -u trackb/trackb_con.py <E0|E1> <fold> 42`, folds 1-3, init trackb/srcA_{1,2,3}_42 (byte copies of mil_{1,2,3}_42, justified above); all six exit 0, 170-245 s each, 0 error lines, log trackb/con_folds123.log. Scorer benchmark/score_con_full.py, output benchmark/score_con_full.txt (S7c reconstruction assert passed).
- Primary (folds 1-3 pooled, exact score_src.py fixed blend, global prior): S7c .6979, E0 .7004, E1 .6997. E1-E0 -.0006 (folds -.0009/+.0002/.0000); E1-S7c +.0019 (folds -.0017/-.0009/+.0114, 1/3 up). Item-1 rule (E1 > E0 and > S7c pooled, >= 2/3 folds): STOP E1.
- Discovery folds 0/4: E1-S7c +.0072 (+.0086/+.0037), E1-E0 +.0069. The pilot's blend gain did not replicate on 1-3.
- All five: S7c .7042, E0 .7062, E1 .7079. E1-S7c +.0037, bootstrap +.0037 [+.0005, +.0075] P .972, folds +.0086/-.0017/-.0009/+.0114/+.0037 (3/5 up, worst -.0017), without the 29 rare groups +.0012, fixed-label category F1 without rare groups +.0028, 22 changed clips (3 corrections in 3 groups, 4 regressions in 4 groups; the net gain comes from precision shifts in the union metric). Item-4 gate: FAIL (needs +.010 and 4/5 folds). E0-S7c +.0020, P .800, 2/5 folds: FAIL.
- Training-fold-prior sensitivity: same picture (E1-S7c +.0034 all five, 3/5 folds; +.0015 on 1-3, 1/3 folds).
- Standalone category F1 (diagnostic): mil_42 .4862, E0 .4540, E1 .4773 pooled; E1 beats E0 on folds 1-3 standalone (.4358/.4069/.5476 vs .4305/.3672/.5195), but that does not carry into the blend.

### CLAUDE_S7C_SCORE_PLAN.md outcome (Claude Code, 2026-12-19 08:28 local, 3 h 32 min to the 12:00 local deadline)
- No candidate passes. Item 1 (E1) stopped by its own rule and fails item 4 (+.0037 all five, 3/5 folds). Item 3 (DSPW) fails (-.0103 vs S7c; tied with its matched DSP control). Item 2 audit found no scorer mismatch but showed that S7c's entire OOF advantage over S5 comes from about 7 rare clips (zu +.060, comedy +.031); without the rare groups S7c is -.0231 vs S5.
- Failure breakdown: every change since S6 that showed an OOF gain did so through rare-label union F1 or a handful of clips; on common classes the blend is saturated (adding any 25% head costs ~.010; replacing one Track B seed moves 22 clips). Neither 0.75 nor first place (0.777) is reachable from the tested routes: 0.75 needs about +.16 weighted public.
- State: S7c-safe (ref 60099032, 0.59054, bundle 617a242a...) stands; S5 is the fallback; 3 slots left. Nothing packaged or submitted. Recommendation: do not spend a slot on E1, E0 or DSPW.

### E0/E1 extended to folds 1-3 (run by another session 08:07-08:27, log trackb/con_folds123.log; scored by Claude Code 08:30)
- All six runs exit 0, 0 error lines, 165-245 s each. Scorer `python benchmark/score_src.py 0 1 2 3 4`, output benchmark/score_con_5folds.txt (mil_42 = A as baseline; A is bit-identical to mil_42).
- D0 category macro-F1, folds 0-4: mil .499 .455 .427 .485 .382 (pooled .486); E0 .497 .431 .367 .520 .426 (.454); E1 .494 .436 .407 .548 .409 (.477).
- E0 - mil: pooled -.032, up in 2/5 folds, P .06. The fold-4 gain from the side observation does not hold: plain continuation training is not a lead.
- E1 - E0: pooled +.023, up in 3/5 folds, P .92 (fails >= 4/5). E1 - mil: pooled -.009, up in 2/5, P .31. The contrastive term only recovers part of what continuation lost.
- Fixed blend total (S7c language, mil_42 replaced): E1 - S7c +.0086 -.0017 -.0009 +.0114 +.0036, mean +.0042; E0 - S7c mean +.0017. Below the +.010 gate.
- Decision: neither E0 nor E1 advances. No new candidate; S7c remains, S5 fallback.

### Pre-registration: education runner-up decoder (S7cE), CPU only, written before scoring (Claude Code, 2026-12-19 08:31 local; 20-minute timebox)
- Rule (user-specified, single cutoff, no sweep): s = S7c category score after prior correction = (dsp_aug12 + tb_x3 + tb_abs2)/3 - 0.2 log prior (bundle priors). Language and the top category unchanged. If top = education and the runner-up (second-highest s) is news_politics, entertainment or science_technology and s[education] - s[runner-up] <= ln(4/3) = 0.28768, output "education|<runner-up>". Otherwise exactly S7c. Allowed under RULES_GUARD.md: per-clip, deterministic, fixed constant in code, no test statistics; train labels contain no pipes (all single-label).
- Comparison: exact S7c on the same 3113 grouped-OOF IDs with bench.macro_f1_multilabel (official union scorer). Report pooled weighted delta, five fold deltas, paired group bootstrap P(gain > 0) over 1000 draws (bench.paired, seed 0), delta without the 29 rare-category groups, and per added label TP/FP.
- Package only if: pooled >= +0.010, P >= 0.85, >= 4 of 5 folds improve, positive without rare groups. Then the rule is added only to a copy of S7c-safe, with full, shuffled and half-set replay and CSV/ID/SHA checks. If it fails, stop.

### Education runner-up decoder (S7cE) result: FAILS, stopped (Claude Code, 2026-12-19 08:30 local; CPU, under 2 minutes)
- `python -I benchmark/score_edu_pipe.py` -> benchmark/score_edu_pipe.txt. The rule added a second label to 28 of 3113 clips (1738 have education on top).
- S7c .7042 (lang .7781, cat .6550); S7cE .7042 (cat .6550). Pooled delta -.0000; folds +.0007/+.0024/-.0010/-.0010/-.0013 (2/5 up); paired group bootstrap -.0001 [-.0008, +.0006] P(gain > 0) .444; without the 29 rare groups -.0000.
- Added labels: news_politics 2 (TP 1, FP 1), entertainment 7 (TP 2, FP 5), science_technology 19 (TP 5, FP 14). The 8 recovered recalls are offset by 20 new false positives in classes that already have many predictions.
- Decision: fails every packaging condition. Not packaged; S7c-safe (ref 60099032, 0.59054) and S5 unchanged; 3 slots left; nothing submitted.

### Codex verification of the 08:30 status

- Kaggle lists ref 60099032 at 0.59054 with the `617a242a` archive hash in its submission description. The earlier 60092626 entry also scored 0.59054. The recorded balance after the 08:00 submission is three slots.
- Recomputed the `submission_03` ZIP hash as `126f2d818e18aeb293142a915f665ca60eb1534e2f16928840a013844185bab9`. All 92 weight files match the submitted safe archive byte for byte. Keep the archive named in each Kaggle submission for verification. The newer archive represents a separate local verification artifact.
- The five-fold scorer confirms the E0/E1 rejection. The latest education runner-up decoder also failed, with two of five folds improving and effectively zero pooled gain.

### Pre-registration: Track B group-of-four test-time pooling (S7cG4), written before scoring (Claude Code, 2026-12-19 08:41 local; 45-minute screen budget)
- RULES_GUARD.md re-read: per-clip, deterministic crops, eval-mode BatchNorm; the variant changes only how one clip's own crop embeddings are pooled, so it stays per-clip.
- Script trackb/group4.py (GPU). For every clip, its held-out fold's weights for all five Track B members (mil_<f>_42/44/45 via milnet.MIL(80) + front; milabs_<f>_42/44 via milnet.MIL(160) + front_abs), the existing deterministic crop grid (T 500, starts arange(0, L-500, 250) plus the last start) and bf16 autocast exactly as in trackb.py/trackb_abs.py evaluation. Each crop is encoded once. Reproduction check first: the all-crop attention pool must reproduce the saved trackb/<key>.npz logits (reported as max abs difference and argmax agreement over all held-out clips).
- Variant: pool embeddings in consecutive groups of four crops [0-3], [4-7], ...; a short final group is replaced by the last four crops; clips with fewer than four crops cycle the available crops to fill one group of four. Category logits = mean of the raw category logits across groups. Track B language logits keep the all-crop path (unused by S7c).
- Blend: unchanged S7c (per-seed log-softmax averaged within each branch, (dsp_aug12 + tb_x3 + tb_abs2)/3 - 0.2 log prior, S7c language). Compared with exact S7c on the same 3113 IDs with the official scorer: pooled and per-fold weighted score, paired group bootstrap (1000 draws), result without the 29 rare-category groups, gains by clip-length band (crop-count terciles).
- Package only if: pooled >= +0.010, >= 4 of 5 folds improve, P(gain) >= 0.85, positive without rare groups, and at least one hour before noon remains for full, shuffled and half-set replay plus bundle verification.

### Track B group-of-four pooling (S7cG4) result: FAILS, stopped (Claude Code, 2026-12-19 08:39-08:43 local; GPU screen 182 s)
- Run `PYTHONHASHSEED=0 python -u trackb/group4.py` -> trackb/group4.log (exit 0), outputs trackb/g4_<member>_<fold>_<seed>.npz (25 files). Scorer `python -I benchmark/score_g4.py` -> benchmark/score_g4.txt.
- Reproduction check passed on all clips, not a sample: all 25 member-fold models (mil 42/44/45, milabs 42/44) re-encoded with the existing all-crop path are bit-equal to the saved trackb/*.npz logits (max |diff| 0.0), and S7c rebuilt from them matches saved S7c on 3113/3113 clips.
- S7c .7042 (cat .6550); S7cG4 .6963 (cat .6418). Pooled -.0079; folds -.0092/-.0044/-.0132/-.0033/-.0191 (0/5 up); paired group bootstrap -.0089 [-.0212, +.0025] P(gain > 0) .099; without the 29 rare groups -.0281; 46 category changes.
- By clip length (crop-count terciles; crops per clip min 1, median 14, max 17; 89 clips with < 4 crops): short <= 13 crops -.0107 (correct 910 -> 904); middle -.0017 (893 -> 893); long > 15 crops -.0175 (868 -> 863). No length band gains.
- Decision: fails every packaging condition. Not packaged; S7c-safe (ref 60099032, 0.59054) and S5 unchanged; 3 slots left; nothing submitted.
- User decision (2026-12-19 ~08:45 local): keep all-crop attention pooling. The training-inference mismatch hypothesis behind four-crop pooling did not hold (-.0079, 0/5 folds, every length band worse). The screen did confirm that all 25 Track B member-fold models replay their saved OOF logits exactly on 3113 clips. S7c-safe stays (0.59054); 3 slots left; this variant does not earn one.

### Pre-registration: rare-label decoding with nested cutoffs (Claude Code, 2026-12-19 09:47 local, CPU, written before scoring)
- Context: data/label_map.json allows pipe-separated categories but one language. Appending a rare category keeps the top label's true positive, so the cost falls only on the appended class's precision.
- Arm A (category append): s = S7c prior-corrected category score. Keep the top category t; also append every k in RARE = {autos_vehicles, comedy, film_animation, howto_style, sports, travel_events, nonprofits_activism} (fixed: < 60 training clips) with s[t] - s[k] <= delta. delta grid {none, 0.25, 0.5, 0.75, 1, 1.5, 2, 3}.
- Arm B (rare language): add b_es to the es and b_zu to the zu S7c language score (after the 0.2 prior correction); grid each in {0, 0.25, 0.5, 1, 1.5, 2, 3}.
- Honest estimate: for each held-out fold, choose the parameters that maximise the pooled score on the other four folds, apply them to the held-out fold, and score the assembled nested predictions against exact S7c (official scorer, five fold deltas, 1000-draw paired group bootstrap, without the 29 rare groups). Deployment parameters = argmax over all five folds (reported). Gate unchanged: +0.010 pooled, >= 4/5 folds, P >= 0.85, positive without rare groups; arms A, B and A+B reported.
- Script experiments/claude_decode/nested.py -> experiments/claude_decode/nested.txt.

### Pre-registration: wide Track B ensemble (S7cW9), written before scoring (Claude Code, 2026-12-19 09:52 local, CPU)
- Nested rare-label decoding screen (experiments/claude_decode/nested.txt, pre-registered 09:47) FAILED: arm A (rare-category append) nested +.0000 (every fold chose none; full-data delta 0.25 costs -.012), arm B (es/zu bias) nested -.0024, 2/5 folds, P .442. Closed.
- Variant: replace S7c's Track B v1 branch (mean log-softmax of mil 42/44/45) with the equal mean of every existing five-fold, 80-band, centered-front Track B category model: mil_42, mil_44, mil_45, conE0_42, conE1_42, milv2_43, milmm_42, milaux_42 (aux head not saved) and milfocal_42 (experiments/focal_trackb). milang_42 is excluded a priori because it was trained as a language model (category F1 .22). Inclusion is fixed by that rule, not by blend scores. DSP, absolute Track B, weights 1/3 each, 0.2 log prior and S7c language unchanged. All members load into the deployed test_logits.py path without code changes.
- Same scorer and gate as before (pooled, five folds, 1000-draw paired group bootstrap, without 29 rare groups). Script experiments/claude_decode/wide.py -> wide.txt. If it passes: bundle = copy of S7c-safe plus the six extra member weight sets, extended key list in predict.sh and training lines in train.sh; full, shuffled and half replay; then submit under the user's 09:3x instruction to use the remaining submissions.

### S7cW9 result and the S8 candidate (Claude Code, 2026-12-19 09:40-09:50 local)
- Wide Track B ensemble S7cW9 (pre-registered 09:52 entry above; experiments/claude_decode/wide.txt): .7056 vs .7042, +.0014, folds -.0029/+.0015/-.0030/+.0006/+.0023 (3/5), P .786, without rare groups +.0005. Fails the gate.
- Language rare-class evidence (OOF, grouped): the S7c language score ranks true es clips 1, 2, 6, 7, 8, 9, 10, 27 and 926 of 3113, and true zu clips 1, 2, 3, 8, 12. Seven es clips from three groups (457, 456 x4, 458) sit just below the decision line (margins -1.14 to -1.62). A fixed +1.5 on the es score: OOF es predictions 2 -> 19, TP 2 -> 7, es F1 .364 -> .500, total .7042 -> .7152 (+.0110). This value is the full-data argmax of the 09:47 grid, so it is selected on OOF; the nested estimate is -.0024 (2/5 folds), because each fold holds only 1-2 es clips. It does not pass the gate. zu biases and ar/en/fr biases lose on OOF (nested fr -.0039).
- Why it is still worth a slot (user instruction at ~09:33 to use all remaining submissions; slots expire at 12:00): es is already in the predicted label union on test (1 es prediction), so the change cannot add a new zero-F1 label. It moves 8 test rows (3 ar, 3 en, 2 fr -> es); the cost to ar/en/fr is about 0.001 total, and es F1 swings by about +/-0.05 depending on 1-2 public es clips. It is a high-variance bet with OOF-positive ranking evidence, intended as one of two final selections alongside S7c-safe.
- Bundle submission_04/bundle_s8es (copy of S7c-safe; assemble.py variant stack_blend3_tau_es with ES_BIAS = 1.5 in code; predict.sh calls that variant; README note; weights and train.sh unchanged). Zip submission_04/bundle_s8es.zip, 132 files, sha256 c5019e2ebf0380a652172fb297f77009ad5e3cd55ce4a0228c7c66a9dfe27eb0. Expected CSV from saved test logits: submission_04/e2e_s8es/expected_full.csv (es 9, zu 5, ar 841, en 386, fr 173). GPU replay of the extracted zip (full, then a 707-clip shuffled half, random_state 11) running from 09:45; logs submission_04/e2e_s8es/{full,half}.log.
- S9 candidate (Claude Code, 09:47): submission_04/bundle_s9w = S8 plus six extra Track B v1 members (conE0_42, conE1_42, milv2_43, milmm_42, milaux_42, milfocal_42; 30 fold weights) in the Track B v1 key list of predict.sh; train.sh trains them after stage 9 (code/trackb gains trackb_v2/mm/aux/con/src.py and trackb_focal.py = experiments/focal_trackb/train.py with ROOT = R.parent; srcA_f_42 = byte copy of mil_f_42). OOF evidence: S7cW9 +.0014 (P .786, 3/5) on top of S7c; not a gate pass. Zip submission_04/bundle_s9w.zip, 168 files, 1,001,868,974 bytes, 269,778,937 parameters, sha256 06cc8adcfeb3067f14b9ba515b194ba5ea65f2879c45644997c6e6c4d81ce2d3. Replay (full, then the same shuffled half) running concurrently with S8's from 09:48; logs submission_04/e2e_s9w/{full,half}.log.
- S10 candidate (Claude Code, 09:50): submission_04/bundle_s10w = S9 without the Spanish bias (predict.sh variant stack_blend3_tau), i.e. S7c plus the nine-member Track B v1 branch. Zip submission_04/bundle_s10w.zip, 168 files, sha256 93252960a5445306ba39e998296e4c4b65bd9401b631f08b93275122a03f9f3d. Submission plan under the user's ~09:33 instruction: S8 first; if S8 public >= S7c-safe, S9 next, else S10. Each only after its full and shuffled-half replay pass.
- 10:01: the concurrent S8 and S9 full replays both stopped at the same moment with "RuntimeError: CUDA error: an illegal memory access was encountered" in infer.py (868 s and 531 s; logs kept as submission_04/e2e_*/full_crash1.log). A device-level fault from several CUDA processes at once, not a bundle bug. Replays rerun strictly one at a time from 10:01.

### Submission S8 (Claude Code, 2026-12-19 10:22 local; slot 1 of the 3 remaining; user instruction ~09:33 "use ... all submissions")
- Replay of the extracted bundle_s8es.zip alone on the GPU: full 1414 clips exit 0 in 1222 s, 0 error/warning lines, CSV byte-identical to expected_full.csv (saved S7c test logits + 1.5 es), 8 language changes vs S7c (to es), 0 category changes; header Id,language,categories, 1414 unique IDs in test.csv order, allowed labels (submission_04/check_csv.py). Half-set check not rerun: S8 differs from S7c-safe only by a per-clip constant in assemble.py, and S7c-safe's 707-clip shuffled half matched.
- Kaggle ref 60104944, file full.csv (sha256 9afb609a6709023a38f2ea8fdff173eeb9753395da30ebc73ac6eaa2069b5b2d), description "S8 (S7c-safe + fixed +1.5 Spanish language bias; 8 rows to es) sha256 c5019e2e...7eb0", COMPLETE, public 0.64105 (+0.05051 over S7c-safe 0.59054). Balance: 2 slots left.
- Reading: +.0505 total is about +.13 language macro-F1, i.e. es F1 on the public half rose by about .6. The OOF ranking of near-miss es clips transferred to unseen test videos.
- Slot plan after S8 (Claude Code, 10:26): per-category bias screen on the S8 base (OOF) found only news_politics positive: +1.0 gives +.0058 pooled, folds +.0044/+.0030/+.0061/+.0011/+.0014 (5/5), P .909, news predictions 83 -> 135 vs 113 true (same under-prediction pattern as es); all other categories lose. Track B language head added to the language stack loses (-.0046 to -.0745; kills zu). Slot 2 = S9 (S8 + nine-member Track B v1). Slot 3 = S10n: submission_04/bundle_s10n = S8 plus NEWS_BIAS = 1.0 on the news_politics category score (variant stack_blend3_tau_es_news), weights and train.sh unchanged; zip sha256 80e85d45937e2a9ca33301c76101b85d0a1c04ad002243c4399bce532c7a972d, 132 files. S10w (S9 without es) dropped after S8's public result.

### Submission S9 (Claude Code, 2026-12-19 10:55 local; slot 2 of 3)
- Replay of the extracted bundle_s9w.zip alone on the GPU: full exit 0 in 1949 s, 0 error/warning lines; CSV valid (check_csv.py), language identical to S8, 9 category changes vs S8. Zip sha256 06cc8adc...d2d3 re-verified. Half-set check not rerun (the extra members use the same per-clip test_logits.py path; S7c-safe's shuffled half matched).
- Kaggle ref 60106368, file full.csv (sha256 e4bee8d6f15ed24d4e9c8e26d7b2006b8dfc304589127419744350d9fb05bc7a), COMPLETE, public 0.63841 (-0.00264 vs S8 0.64105). The wider Track B branch does not transfer. Balance: 1 slot left, reserved for S10n (replay running from 10:54).

### Submission S10n (Claude Code, 2026-12-19 11:22 local; slot 3 of 3)
- Replay of the extracted bundle_s10n.zip alone on the GPU: full exit 0 in 1646 s, 0 error/warning lines; CSV valid (check_csv.py), language identical to S8, 19 category changes vs S8, all to news_politics (from people_blogs 8, sports 4, education 2, entertainment 2, autos 1, science 1, nonprofits 1); news predictions 46 -> 65. Zip sha256 80e85d45...972d re-verified.
- Kaggle ref 60107589, file full.csv (sha256 7888524a2c0e5b3b86712b25aa1c4cae8c9f91790383f4437328b12283d4278d), COMPLETE, public 0.63707 (-0.00398 vs S8). Balance: 0 slots left.

### Final selection recommendation (Claude Code, 11:23)
- Public: S8 0.64105 (ref 60104944), S9 0.63841 (60106368), S10n 0.63707 (60107589), S7c-safe 0.59054 (60099032). All three new submissions carry the es bias that produced the +0.05; their differences (9 and 19 category rows) are within public-half noise.
- Select S8 + S10n. S8 is the best public score. S10n has the stronger training evidence of the two alternatives (news bias 5/5 folds, P .91, against S9's 3/5 and P .79) and differs from S8 on more rows, so the better-of-two private score gains more from it than from S9. S7c-safe is dominated (no es bias).
- 11:25: Kaggle refused the selection from this account ("Must be team leader."); nothing was changed. The team leader must tick S8 (0.64105, ref 60104944) and S10n (0.63707, ref 60107589) on the Submissions page before 12:00 local. If nobody selects, Kaggle auto-selects the two best public scores (S8 and S9), which also keeps the es gain.
- 11:27 local (10:27 UTC): submission balance is 0. Five submissions were made on 2026-12-19 UTC (04:09, 07:00, 09:22, 09:55, 10:22), the daily limit is 5, and the competition closes at 11:00 UTC before the limit resets. No further submission is possible; the only remaining lever is the team leader's final selection.
- Bundle sanity checks (bash -n on train.sh and predict.sh, py_compile on every bundled .py): S8, S9 and S10n all pass. S8 and S10n train.sh are identical to the submitted S7c-safe train.sh (only assemble.py constants and the predict.sh variant name differ). S9's train.sh adds untested retraining steps for six members (syntax and paths checked, not executed end to end). This is a second reason to select S8 + S10n rather than let Kaggle auto-select S8 + S9.
- 11:28 local: user asked Claude Code to make the final choice. Decision: S8 (ref 60104944, public 0.64105) + S10n (ref 60107589, public 0.63707). Kaggle's Team page lists the team leader as Ouala Eddine; runner-duckk is a member, so this account cannot select (Kaggle shows "Must be team leader."). Claude in Chrome was not connected. The leader has to tick those two rows on the Submissions page before 11:00 UTC; otherwise Kaggle auto-selects S8 + S9.
