# Noisy Tongues rules

Read [RULES_GUARD.md](RULES_GUARD.md) before every step. It contains the full local constraints and bundle contract. This checklist summarizes the main checks.

- Train from scratch offline on provided training data only. No external weights, data or test-derived training signals.
- Keep predictions deterministic per clip. Check invariance to shuffling and removing other test clips. Never group test clips or infer their sources.
- Tune thresholds on out-of-fold training predictions only. Predict at least one category per clip.
- Score with 0.4 × language macro-F1 + 0.6 × category macro-F1. Report both components. Use train-only grouped validation to check source leakage.
- Respect the 900 million parameter cap, safetensors-only weights directory and required scripts. Verify two offline training runs. Retain each submitted bundle and include its SHA-256 in the submission description.
- Keep code and data team-private and follow the guard’s licensing constraints.
