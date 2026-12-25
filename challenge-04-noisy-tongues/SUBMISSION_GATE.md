# Submission gate (Challenge 4, from 2026-12-18 23:45)

A candidate is uploaded only when every item passes. Record each item in comparisons.md before the upload.

1. **One change.** The candidate differs from the current control in one named component. The blend rule is written down before its OOF score is seen.
2. **Control.** The control is the best public submission with a full OOF record (now S5: category OOF .5973, weighted .6092, public .58999). All comparisons use the same grouped folds (grouped_01/folds.csv) and fixed S4 language predictions unless language is the change.
3. **Evidence.** Pooled grouped OOF gain ≥ +0.010 on the weighted score, and a proxy-group bootstrap (1000 resamples) with P(gain > 0) ≥ 0.85. Report both components, fold-by-fold scores and per-class prediction counts.
   - Calibration of this rule: S5 vs S4 had P = .58 (public +.009, partly luck); S6 vs S5 has P = .91, mean +.018.
4. **Probe exception.** A change that local data cannot measure (e.g. es/zu with 9 and 5 clips) may use at most one submission per day, labelled "probe" in its description, with the expected effect written down first.
5. **Prediction drift.** Compare the candidate's test prediction distribution with its OOF distribution per head. Explain any class whose share moves by more than 5 points.
6. **Bundle.** predict.sh on the 707-clip shuffled half-set matches the full CSV 100%; CSV has 1414 rows, test IDs, valid labels; train.sh updated for every new weight; bundle SHA-256 in the description.
7. **Benchmark.** When the team benchmark (being built for Challenge 2) is ready and validated here, it replaces item 3's OOF check as the primary comparison.
