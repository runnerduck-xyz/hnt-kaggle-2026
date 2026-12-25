# Paste into your coding agent

Take over HNT Challenge 2, Plankton, from my Mac. Set up the project from the private Drive handoff and read `HANDOFF_NABIL.md`, `AGENTS.md`, `rules.md`, `approaches.md`, and `comparisons.md`. Use the Mac for inspection, rescoring, and CPU inference. Use a private Colab T4 from the Mac for CUDA training. Save new artifacts to the team Drive.

Keep v1 (public score 0.57712) as the fallback. Reproduce its bundle checks and review the finished v11, v13, and seed-1 v1/v12 results. Measure the seed-to-seed variation. Run a small matched v1 vs. v11 screen on two standard class holdouts with `src/scratch_eval.py`. Change only `--bgsub`. Compare known macro F1, unknown F1, their product, and the worst split at the same train-derived quantile. Freeze the scoring rule before checking fresh class pairs. Expand only if a gain holds on fresh data. Keep each run reproducible and record its command, splits, seed, scores, and output paths in `comparisons.md`.

Train from scratch on the supplied training images, stay within 5M values, and keep test inference independent per image. Preserve the submission hold. Return the best validated candidate with its bundle hash and shuffled/half checks for Codex review. Claude Code owns any approved Kaggle submission.
