# Local validation benchmark for a hidden macro-F1 (union-of-labels) leaderboard with grouped (source-video) test data

Context assumed from the assignment: the test set has ~266 unseen source videos and ~1414 clips. The public LB uses ~34% of the test set, so roughly 90 videos / 480 clips public and roughly 176 videos / 934 clips private, if the split is by clip or by video; the split unit is unknown. Training data has ~600 source-video groups, rebuilt by clustering. The metric is macro-F1 over the union of labels in y_true and y_pred, which is sklearn's default.

Sources used: scikit-learn docs, plus primary papers (SIGKDD Explorations, NeurIPS, MLSys, JMLR, ICML/arXiv). I read no Kaggle discussions, notebooks or write-ups. Two full-text PDFs were read locally after extracting their text: Forman & Scholz 2010 and Roelofs et al. 2019. The Blum & Hardt 2015 Ladder paper and Bouthillier et al. 2021 were read the same way.

---

## 1. Grouped cross-validation design (GroupKFold vs StratifiedGroupKFold vs LOGO; repeats; very rare classes)

### Takeaway
Use **StratifiedGroupKFold (SGKF) with a small k (4–5)** on the rebuilt video groups. Repeat it over several seeds or randomized group orderings. sklearn's SGKF is a greedy, mostly deterministic assignment and its `shuffle=True` adds very little randomness. Classes with 4–9 clips in 4–6 groups need k ≤ the number of groups per class, or a custom assignment, so that every fold has each class in both train and test. LeaveOneGroupOut gives per-fold scores that are useless for macro-F1, because each fold holds one video and therefore only a few classes.

### Cited Findings
- GroupKFold "ensures that the same group is not represented in both testing and training sets". Fold sizes are unequal because of imbalance, and "If class proportions must be balanced across folds, StratifiedGroupKFold is a better option." — [sklearn CV user guide](https://scikit-learn.org/stable/modules/cross_validation.html)
- GroupKFold with `shuffle=False` tries to put the same number of samples in each fold. With `shuffle=True` it tries to put an equal number of distinct groups in each fold and "does not account for group sizes". GroupKFold test sets form a complete partition of the data. — [sklearn CV user guide](https://scikit-learn.org/stable/modules/cross_validation.html)
- SGKF "greedily assigns each group to one of n_splits test sets, choosing the test set that minimises the variance in class distribution across test sets". Groups are processed from highest to lowest variance in class frequency, so large single-class groups are placed first. — [sklearn CV user guide](https://scikit-learn.org/stable/modules/cross_validation.html)
- SGKF caveat: "With the current implementation full shuffle is not possible in most scenarios". With `shuffle=True`, groups are shuffled, then stable-sorted by the std of their class distribution, so "only groups with the same standard deviation of class distribution will be shuffled". SGKF "might produce imbalanced splits even if perfect stratification is possible", and when groups have similar class distributions "using GroupKFold is better". — [sklearn CV user guide](https://scikit-learn.org/stable/modules/cross_validation.html)
- LeaveOneGroupOut is the same as GroupKFold with n_splits equal to the number of groups. LeavePGroupsOut leaves out every combination of P groups, so test sets overlap when P>1. GroupShuffleSplit draws random group-held-out splits with no guaranteed relation between test sets, sampled "with replacement" from the LeavePGroupsOut splits. — [sklearn CV user guide](https://scikit-learn.org/stable/modules/cross_validation.html)
- Without stratification, folds with undefined precision or recall for a rare class push fold-averaged F-measures into large bias. Forman & Scholz found that unstratified 10-fold CV makes the zero-substitution estimators substantially negatively biased already at 5% positives. — [Forman & Scholz 2010, SIGKDD Explorations 12(1)](https://www.dcc.fc.up.pt/~ines/aulas/1516/DM1/Papers/v12-1-p49-forman-sigkdd.pdf)
- Bouthillier et al. recommend using multiple data splits, for example random out-of-bootstrap splits, because the test subset "is arbitrary" and "Improvements smaller than this variance observed on a given test set will not generalize". — [Bouthillier et al. 2021, MLSys (arXiv:2103.03098)](https://arxiv.org/abs/2103.03098)

### Inferences
- With rare classes spread over only 4–6 video groups, k=5 SGKF can place each group of a rare class in a different fold, so the class appears in every test fold. With k>groups, some folds have no example of the class. Under union semantics, any false-positive prediction of that class in such a fold then adds a class with F1=0.
- Pure GroupKFold, which balances sample counts only, will often put two or three of a rare class's 4–6 groups in one fold. A fold whose train split then holds only one or two of the class's groups underestimates what the final model, trained on all data, can do for that class.
- **Practical design:** run 5-fold SGKF and repeat it R=3–5 times with different group orderings. Because sklearn's shuffle barely randomizes, permute the group IDs, or randomize the processing order among groups with similar class std, or write a simple greedy assignment with random tie-breaking. Repetition gives every clip several OOF predictions from different training partitions. Averaging the repeats estimates the split-induced variance that Bouthillier et al. say must be included.
- The fold model is trained on about 80% of the groups (~480 videos), while the final model uses all ~600. Expect a small pessimistic bias in local scores relative to the LB. It affects all candidates similarly, so it matters less for ranking models.
- **Cluster quality matters as much as the splitter.** If the video-group rebuild under-merges, putting clips of one video in two groups, the CV leaks and becomes optimistic, and it rewards models that memorize video-specific background. A conservative choice is to over-merge (looser cluster threshold). It costs a little fold balance but protects against leakage.

### Gaps
- I found no academic source that quantifies how imperfect group rebuilding (clustering errors) biases grouped CV. The recommendation to over-merge is my inference.
- I found no primary study of SGKF behaviour when classes have fewer groups than folds. The guidance above comes from the sklearn algorithm description.

---

## 2. Pooled OOF vs per-fold averaging for macro-F1; union-label semantics; rare-class variance

### Takeaway
For a fixed label set, pooling TP/FP/FN over all OOF predictions (F_tp,fp) is the nearly unbiased estimator. Averaging per-fold F1 is biased, mostly downward when rare classes give folds with zero predictions, because F is concave. **The leaderboard, however, computes macro-F1 on one finite subset with union labels**, so it carries the same small-sample downward bias and the union penalty for predicting classes absent from that subset. Report the **pooled OOF macro-F1** as the population-level estimate. Separately, report the **distribution of macro-F1 on simulated LB-sized subsets**, which is what actually predicts the LB number.

### Cited Findings
- sklearn `f1_score` `labels` default: "By default, all labels in `y_true` and `y_pred` are used in sorted order", which is the union. Labels "not present in the data can be included and will be 'assigned' 0 samples." — [sklearn f1_score docs](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html)
- `average='macro'`: "Calculate metrics for each label, and find their unweighted mean. This does not take label imbalance into account." — [sklearn f1_score docs](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html)
- When `TP+FP+FN == 0`, F is undefined and by default set to 0.0 with an `UndefinedMetricWarning`. `zero_division=np.nan` (added in 1.3) excludes such classes from the average. — [sklearn f1_score docs](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html)
  - Note: with default union labels, a class absent from both y_true and y_pred is never in the label list, so this case never arises. A class only in y_pred has TP=0 and FP>0, so its F1 is a well-defined 0 and no warning is raised. This follows from the formula F1 = 2TP/(2TP+FP+FN). The docs do not state it explicitly.
- Forman & Scholz compare F_avg (mean of per-fold F), F_pr,re (F of the averaged precision and recall), the tilde variants (skip undefined folds), and F_tp,fp = 2TP/(2TP+FP+FN) on pooled counts. "Only one method is almost perfectly unbiased, Ftp,fp, and therefore it is the recommended way to compute F-measure." — [Forman & Scholz 2010](https://www.dcc.fc.up.pt/~ines/aulas/1516/DM1/Papers/v12-1-p49-forman-sigkdd.pdf)
- Zero-substitution methods (F_avg, F_pr,re) have **negative** bias when folds have undefined precision. Skip-the-fold methods have **positive** bias. F_avg is pulled down because "Given 10-folds, there are ten chances to get an especially low F(i) score by chance". Pooling "reduced the bias by two orders of magnitude" in their experiments. — [Forman & Scholz 2010](https://www.dcc.fc.up.pt/~ines/aulas/1516/DM1/Papers/v12-1-p49-forman-sigkdd.pdf)
- Bias grows "for greater degrees of class imbalance as well as for less accurate classifiers". F_avg "penalizes methods that may occasionally predict zero positives for some test folds", which biases selection toward models that produce more false positives. At ≥5% positives, F_tp,fp also had the lowest variance. — [Forman & Scholz 2010](https://www.dcc.fc.up.pt/~ines/aulas/1516/DM1/Papers/v12-1-p49-forman-sigkdd.pdf)
- Worked example in the paper: on the same predictions, the methods gave 69% F_avg, 73% F_pr,re and 58% F_tp,fp, with "Fpr,re = 1.26× Ftp,fp". — [Forman & Scholz 2010](https://www.dcc.fc.up.pt/~ines/aulas/1516/DM1/Papers/v12-1-p49-forman-sigkdd.pdf)
- sklearn warns that `cross_val_predict` "is not an appropriate measure of generalization error", since pooled predictions come from several different models. It names model blending as a legitimate use. — [sklearn CV user guide](https://scikit-learn.org/stable/modules/cross_validation.html)

### Inferences
- **Union penalty arithmetic.** Suppose a subset has C_true classes and the model also predicts m classes not present in that subset. Then macro-F1 = (Σ F1 over true classes) / (C_true + m), because each spurious class adds a 0 to the mean. On the ~90-video public subset many rare classes will be absent. A single stray prediction of an absent rare class costs about score/(C_true+1), roughly 1–2 points of macro-F1 if C_true is about 50–100.
  - The pooled OOF over ~600 groups contains every class, so it **cannot see this penalty**. This is the strongest reason to also score on subsets.
- Rare classes dominate macro-F1 variance. A class with 1–3 test clips has an F1 that jumps among a few discrete values (for 1 clip: 0, 0.5, 0.67, 1.0 ...) and carries the same 1/C weight as a common class.
- Per-fold average vs pooled. Forman's result says the pooled score is the right estimator of the population F. The LB is a single finite-sample macro-F1, though, so it shares the concavity bias. The LB-predictive quantity is E[macroF1(subset)], not macroF1(pooled). Compute both. Rank models on the subset-simulated metric, with the pooled metric as a sanity check.
- Forman's finding that F_avg favours over-predicting models has a mirror image under union semantics. On small subsets, over-predicting rare classes is punished, because absent classes enter with F1=0. Prediction-rule choices such as class-prior adjustment, rejection or abstention thresholds for rare classes, and top-1 vs calibrated priors should be tuned on the subset-simulated metric, not on pooled OOF.
- OOF predictions pooled from k different fold models are fine for blending or stacking weights (sklearn's legitimate use). Any blend rule tuned on them must be evaluated with nested or held-out selection (section 4).

### Gaps
- I found no paper that analyses macro-F1 bias specifically under union-of-labels semantics on subsamples. The penalty arithmetic above is derived from the metric definition, not from a citation.
- Forman & Scholz studied binary F with 1000-case simulations. Applying their result to multiclass macro-F1 is an extrapolation, but each per-class F in macro-F1 is exactly their binary case.

---

## 3. Simulating public/private LB; group bootstrap, paired bootstrap, permutation tests; shake-up and adaptive overfitting

### Takeaway
Simulate the LB by repeatedly drawing **video-level** subsets of LB size from the OOF predictions: about 34% of 266 ≈ 90 videos for public, and the rest for private. Rescale group counts to the OOF pool size by matching clip counts. Compute sklearn default macro-F1 on each subset. Compare models with a **paired** design: same subsets, difference of scores. Report the distribution of Δ and P(A>B). Kaggle-wide evidence says adaptive overfitting is usually small. Large public/private gaps come mostly from **small or non-i.i.d. test sets**. This test set is about 1414 clips clustered into 266 videos, so it is effectively small, and noise-driven shake-up should be expected.

### Cited Findings
- Roelofs et al. (NeurIPS 2019) analysed 100+ Kaggle competitions. Their conclusion: "the classification competitions on Kaggle show little to no signs of overfitting". Outliers "usually have pathologies such as non-i.i.d. data splits or (effectively) small test sets". Among top submissions, the effect sizes of possible overfitting are "typically small (e.g., less than 1% classification accuracy)". — [Roelofs et al. 2019](https://papers.nips.cc/paper/9117-a-meta-analysis-of-overfitting-in-machine-learning)
- For 34 accuracy competitions with ≥1000 submissions, public − private mean accuracy differences between −2% and +2% were roughly symmetric around zero, with a tail of five outlier competitions. Two of the outliers had private test sets of only **209 and 100** examples, two others had "very small test sets", and the worst had a non-i.i.d. split. — [Roelofs et al. 2019](https://papers.nips.cc/paper/9117-a-meta-analysis-of-overfitting-in-machine-learning)
- "our results for accuracy competitions suggest that at least 10,000 examples is a reasonable minimum test set size to protect against adaptive overfitting." — [Roelofs et al. 2019](https://papers.nips.cc/paper/9117-a-meta-analysis-of-overfitting-in-machine-learning)
- Roelofs' null model: take the submission's errors on the combined test set and randomly re-split into public/private parts of the actual sizes. This gives a p-value for the observed public–private gap, and the scatter plots use 95% Clopper-Pearson CIs. Large rank changes "can be a natural consequence of random noise in the evaluation" when many teams have similar public scores. — [Roelofs et al. 2019](https://papers.nips.cc/paper/9117-a-meta-analysis-of-overfitting-in-machine-learning)
- Blum & Hardt's Kaggle experiment (Photo Quality Prediction: 12,000 test samples, 3,600 public, 8,400 private, 1,785 submissions) re-split the private set into halves 20 times. It showed "the statistical deviations due to random splitting are large relative to the difference in mean scores", and the observed public/private gap was within one SD. — [Blum & Hardt 2015, "The Ladder" (arXiv:1502.04585)](https://arxiv.org/abs/1502.04585)
- Bouthillier et al.: test-set sampling noise for accuracy is well modelled by Binomial(n′, p). The SD of accuracy is several % at n′≈277 and well under 1% at n′=10,000. Bootstrapped case studies matched the binomial model. If errors are correlated (not i.i.d.), "the degrees of freedom are smaller and the distribution is wider". — [Bouthillier et al. 2021](https://arxiv.org/abs/2103.03098)
- Bouthillier et al. recommend P(A>B) = (1/k) Σ 1{R_A,i > R_B,i} over k paired splits. They test H0: P=0.5 for significance and H1: P≥γ for meaningfulness, with percentile-bootstrap CIs, a γ=0.75 threshold "robust across all case studies", and a budget example of k=50 data splits. — [Bouthillier et al. 2021](https://arxiv.org/abs/2103.03098)
- Bates, Hastie & Tibshirani: CV estimates the average error over training sets, not the error of the fitted model. Naive CV CIs "may have coverage far below the desired level" because fold scores are correlated. A nested-CV variance estimator gives "approximately correct coverage". — [Bates, Hastie, Tibshirani 2021 (arXiv:2104.00673)](https://arxiv.org/abs/2104.00673)

### Inferences
- **The effective sample size is the number of videos, not clips.** Clips from one video share background, camera and class, so their errors are correlated, which is the "degrees of freedom are smaller" case in Bouthillier et al. The public LB rests on about 90 independent units and the private LB on about 176. This is well below the size of Roelofs' small-test outliers (100–209) once clustering is considered, and far below the 10,000 guideline. Public LB moves of a few macro-F1 points can be pure noise.
- **Simulation recipe** (inference, built from the cited methods):
  1. Collect OOF predictions for every candidate with the same repeated SGKF splits.
  2. For b=1..B (B≈2000), sample groups without replacement: about 34% of the target clip count for a "public" subset and the complement or a fresh sample for "private", matching test clip counts (~480 / ~934). If the split unit is unknown, run both clip-level and video-level sampling; the video-level spread is the conservative one.
  3. Compute `f1_score(y_true_sub, y_pred_sub, average='macro')` with **default labels** (union), exactly as the LB does.
  4. For pairs of models, store Δ_b on the **same** subset. Report mean Δ, a 90% percentile interval, and P(Δ>0).
  5. Also run a **paired group bootstrap** (resample groups with replacement over the full OOF pool) for a CI on the pooled Δ.
  6. A **group-level sign-flip permutation test** gives an exact p-value: randomly swap A/B predictions per video and recompute Δ.
- The simulated public-subset SD of macro-F1 is the noise floor for reading the public LB. Treat any public LB difference smaller than about 1–2× that SD as uninformative.
- The private test is non-adaptive (used once), so the expected private score ≈ the expected population score. Optimizing hard against the public LB adds variance without signal: about 90 videos is a very small adaptive holdout.

### Gaps
- Kaggle's public/private assignment unit (clip vs video) for this competition is unknown here. It changes the public-score variance substantially.
- I found no paper that gives the bootstrap distribution of macro-F1 under clustered sampling in closed form. Simulation is the practical route.
- I did not fetch Nadeau & Bengio's corrected resampled t-test or Dietterich's 5×2cv test, both classic alternatives for comparing models under CV. They are named here for the report writer, but this session did not verify their details.

---

## 4. Decision thresholds: minimum detectable improvement; multiple comparisons; post-hoc selection of blend rules

### Takeaway
Adopt a two-part rule. (a) Accept a change only if the paired Δ clears a noise-scaled margin: the Ladder's s/√n idea, translated to the group level as mean Δ greater than about 1 SE of the paired group-bootstrap Δ. (b) Accept only if P(A>B) over repeated split×seed runs is at least about 0.75, per Bouthillier. Any rule chosen by searching over many variants (blend weights, thresholds, priors) must be confirmed on a **held-out group set or nested CV**, because selection on a noisy criterion overfits by amounts comparable to real algorithm differences (Cawley & Talbot).

### Cited Findings
- The Ladder releases a new best score only when R_S(f_t) < R_{t−1} − η. Otherwise it keeps the previous best, with scores rounded to multiples of η. With η = O(n^{-1/3} log^{1/3}(kn)), leaderboard error is O(log^{1/3}(kn)/n^{1/3}) for k adaptive submissions. — [Blum & Hardt 2015](https://arxiv.org/abs/1502.04585)
- The parameter-free Ladder: compute the loss vector l_t, s = std(l_t − l_{t−1}) against the current best, and accept only if R_S(f_t) < R_{t−1} − s/√n. This is a one-sided **paired** t-test style threshold, chosen because "A paired test has substantially more statistical power in settings where the loss vectors that are being compared are highly correlated as is common in a competition." — [Blum & Hardt 2015](https://arxiv.org/abs/1502.04585)
- Blum & Hardt's boosting attack shows that a leaderboard reporting with precision finer than 1/√n can be gamed by combining many random submissions. For their n=4000 example, 1/√4000 ≈ 0.0158. — [Blum & Hardt 2015](https://arxiv.org/abs/1502.04585)
- Bouthillier et al.: declare A better than B only if the result is both statistically significant (CI lower bound of P(A>B) > 0.5) and meaningful (P(A>B) ≥ γ, with γ=0.75). Report "all those within the significance bounds", not just the best one. Seeds, data splits and HPO choices all add variance and should be randomized together. — [Bouthillier et al. 2021](https://arxiv.org/abs/2103.03098)
- Cawley & Talbot (JMLR 2010): the variance of a model-selection criterion can cause overfitting in model selection. The resulting degradation "can be surprisingly large", is "often of comparable magnitude to differences in performance between learning algorithms", and common evaluation practices that reuse the selection data suffer selection bias. This applies to any model selection that optimizes a criterion on a finite sample. — [Cawley & Talbot 2010, JMLR 11:2079–2107](https://www.jmlr.org/papers/v11/cawley10a.html)
- Bates et al.: nested CV is needed for honest variance estimates around CV. — [Bates, Hastie, Tibshirani 2021](https://arxiv.org/abs/2104.00673)

### Inferences
- **Minimum detectable improvement (MDI).** From the paired group-bootstrap on OOF, take SD(Δ). A pragmatic MDI is about 2·SD(Δ) for ~95% one-sided confidence, or about 1·SD(Δ) in the Ladder spirit for incremental accept/reject. Compute it per pair, since paired SDs shrink when models are similar.
  - Example of the logic: if simulated public-subset SD(macro-F1) ≈ 0.03 but paired SD(Δ) ≈ 0.008, a +0.01 local gain is detectable locally yet invisible on the public LB.
- **Blend and threshold search.** Split the ~600 groups once into a "selection" half and a "confirmation" half, stratified by class. Fit blend weights, class-prior corrections and rejection thresholds on the selection half's OOF predictions. Report the score of the chosen rule on the confirmation half only. Alternatively run nested CV: an inner loop chooses the rule and the outer fold scores it.
  - Restrict the rule family to a few parameters (e.g., one temperature plus one prior-mixing coefficient) to limit selection variance (Cawley & Talbot).
- **Multiple comparisons.** When comparing M candidates, the best of M noisy estimates is optimistically biased. Either confirm the winner on held-out groups, or apply a family-wise correction (e.g., Bonferroni over the M paired tests). A Ladder-style sequential rule caps the number of "accepted" improvements and so limits adaptivity.
- **Public LB submissions** should follow the Ladder logic too. Treat a new public score as better only if it exceeds the previous best by more than the simulated public-subset SD of Δ for that pair. Never pick final submissions by tiny public deltas.

### Gaps
- No source gives a γ threshold specifically for macro-F1 with clustered rare classes. γ=0.75 comes from Bouthillier's five deep-learning case studies.
- I did not retrieve Varma & Simon (2006) on nested-CV bias with small samples, or Nadeau & Bengio (2003) on the variance of resampled tests. Both are relevant classical references that this session did not verify.

---

## 5. Calibrating the local benchmark against a few known public scores

### Takeaway
With only a handful of public scores, calibration can only check **(i) the level offset** and **(ii) rank consistency**. Each known public score should fall inside the benchmark's simulated public-subset distribution (e.g., its 5–95% band) for that model. Differences between submissions should have the same sign as the paired local Δ when the local Δ exceeds the MDI. If a known public score sits far outside the simulated band, suspect a distribution shift or leakage in the local benchmark, not noise. Roelofs et al. trace large public/private gaps mainly to non-i.i.d. splits.

### Cited Findings
- Roelofs' null-model approach compares an observed public–private gap with the gap distribution from random re-splits of the same predictions. Observed data close to the null is "strong evidence against overfitting", and deviations flag non-i.i.d. splits or small test sets. — [Roelofs et al. 2019](https://papers.nips.cc/paper/9117-a-meta-analysis-of-overfitting-in-machine-learning)
- Blum & Hardt's 20× half-split of the private set showed that observed public-vs-private offsets were within about one SD of random-split noise. Top-50 scores were "highly correlated" across splits, so ranks among close submissions are unstable even when levels are stable. — [Blum & Hardt 2015](https://arxiv.org/abs/1502.04585)
- Bates et al.: CV estimates the expected error over training sets rather than the error of the specific deployed model, so an offset between CV and the actual test score is expected. — [Bates, Hastie, Tibshirani 2021](https://arxiv.org/abs/2104.00673)

### Inferences
- **Calibration procedure:**
  1. For each submitted model with a known public score P_j, compute the simulated public-subset macro-F1 distribution from OOF (median m_j, 5–95% band).
  2. Compute residuals r_j = P_j − m_j. A consistent r (e.g., every r_j ≈ −0.04) means a stable domain offset. The test videos may be harder or differ in class mix, or the clustering is under-merged and leaking. Shift expectations by mean r, but keep ranking on local paired Δ.
  3. If r_j varies a lot across models, more than the simulated band width, the benchmark does not track the LB. The likely causes are: groups leaking (fix the clustering threshold); a class-prior or label-set mismatch between train and test; or the union penalty firing on the test because the models predict classes absent from test. For the last one, compare the number of distinct predicted classes on test vs on simulated subsets.
  4. Check sign agreement: for each pair of public submissions with local |Δ| > MDI, the public Δ should have the same sign. With only about 3–6 points, do not fit a regression slope; use offset plus sign checks only.
- A useful diagnostic with no extra submissions: compare the number of distinct predicted labels on the actual test predictions with the number on simulated subsets of equal size. Under union semantics, an excess of predicted classes on test predicts a lower LB score.
- Because the private LB (~176 videos) is about twice the public size, private-score noise is about √2 smaller than public noise but still large. Final submission choice should rest on the local benchmark: pooled OOF plus subset simulation, with seeds × splits repeats, and the confirmation half for any tuned rule. The public LB should serve as one noisy extra observation.

### Gaps
- I found no academic method designed specifically for calibrating a local validator to fewer than 10 public LB points. The procedure above is my inference, combining the Roelofs null model with paired subset simulation.
- Whether the test videos come from the same distribution (same recording sites or sessions) as the training videos is unknown. If they do not, no i.i.d. resampling scheme can fully predict the LB offset (Roelofs' non-i.i.d. outlier case).
