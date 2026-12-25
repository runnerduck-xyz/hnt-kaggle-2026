# CPU lane preregistration

Test one prespecified inference rule on saved grouped training OOF predictions. No test data, tuning, GPU, upload, or submission.

Hypothesis. One confidently wrong branch can suppress a label supported by the two other branches under the existing mean. Take the median per label of the three existing S7c branch log-probabilities after subtracting each branch's per-clip maximum. The branches are dsp_aug12, tb_x3 and tb_abs2. Retain the original S7c language and 0.2 log-prior correction. Emit one category per clip.

Compare to the exact saved mean-fusion S7c comparator using the official scorer, all five folds, 1,000 paired group draws at seed 0 and the existing 29 rare-group exclusion. Gate requires +0.010 pooled, 4/5 folds up, bootstrap gain probability at least 0.85 and a strictly positive rare-group-excluded delta. Fail closes this lane. Cross-branch errors may be correlated and these validation folds have already been queried in prior experiments, so any pass is exploratory pending parity and user approval.
