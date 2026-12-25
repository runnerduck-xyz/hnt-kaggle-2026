# Claude Code handoff

You execute. Codex supervises, researches, and reviews the evidence. Plankton is the priority on the laptop GPU. Noisy Tongues remains second. The approved order is v11 Plankton, then S7 verification. Honor the organizer's freeze and the user's hold on submissions. Read [freeze_plan.md](freeze_plan.md), [Plankton rules](challenge-02-plankton/rules.md), and both experiment records before starting.

## Recover the run state first

At 01:02 local on December 19, 2026, the laptop was running Plankton `final_v1r_baseline_s1` as PID 7824. The log reached epoch 20/80 without a traceback. The GPU was at 98% utilization. This confirms the local baseline was alive at inspection. Colab bridge processes alone do not establish that a remote training job is alive.

1. Check the current process, last log timestamp, config, and output weights. Inspect the exact Colab runtime and last cell output for v11 and v13. Record the actual stop reason if the runtime provides one. Count a run as complete only if its expected artifacts and checks exist. Preserve partial logs.
2. Finish the seed-1 baseline if it is still progressing and the freeze permits work. The current trainer saves its final safetensors after training. If a run has died and no restorable checkpoint exists, rerun the same seed and config in a fresh output directory. A final weights file alone cannot restore optimizer, scheduler, scaler, or RNG state.
3. Serialize laptop bundle launches. `runs/run_final.sh` copies the active config into the shared `bundle/configs/final.json` before training and zips from there afterward. A concurrent launch can change the config captured in the archive. Use a private bundle copy per run if overlap is needed. Capture unfiltered stdout, stderr, and exit status.

## Execute the next Plankton decision

**First candidate is v11 background subtraction with the full frame.** v10 crop and v12 crop plus subtraction already produced checked bundles. Reuse their artifacts for follow-up comparisons. Check for completed v11 outputs before launching the same recipe twice. If absent, use the laptop after the baseline GPU block:

```bash
bash runs/run_final.sh runs/configs/v11_bgsub.json runs/final_v11_bgsub_s0 0
```

Run from `Challenge 2`. If the output path already exists, choose a fresh directory. Verify that validation uses the same per-image preprocessing as the bundle. Compare v11 against v1 at matched seed, splits, resolution, scoring and cutoff policy. Report mean and worst local K×U, known accuracy before rejection, rare-known false rejection, and unseen-species recall at matched known acceptance. Use a fresh holdout to check the winner. Report seed-to-seed baseline variation separately. Test-score distributions and public leaderboard probes must stay out of fitting and calibration.

If v11 yields no stable improvement, run one cheap scoring experiment before another long fit. Compare a train-fitted ViM residual score against the current relative Mahalanobis plus entropy score on the same validation embeddings and classifier logits, if available. Hold classification fixed. Fit all projection and score parameters within the training split, choose on development pairs, and confirm on fresh species pairs. Use a legal aggregate projection within the 5M stored-value cap. ReAct is a fallback experiment if the activation features and classifier head can be replayed. Do not adopt either without a paired gain. [ViM](https://arxiv.org/abs/2203.10807) · [ReAct](https://arxiv.org/abs/2111.12797) · [Plankton evaluation study](https://arxiv.org/abs/2605.15835)

## Close the Noisy Tongues verification

The latest local record says the exact S7 bundle already passed the 707 shuffled half-set replay with identical predictions. Confirm the archive hash, check retained logs, and record whether the full offline rebuild has been replayed end to end. Distinguish prediction parity from retraining evidence. S7 reports 0.6864 weighted OOF versus S6's 0.6204. Three Zulu clips contribute to the validation gain, and S6 and S7 flag the same five test IDs as Zulu. Keep S5's 0.58999 as the public control until an authorized submission produces a score. [Logit adjustment](https://arxiv.org/abs/2007.07314)

## Report for Codex review

Return run IDs, exact commands, current stage or exit error, elapsed time, matched split scores, parameter counts, CSV parity, and bundle hashes. Record results in each challenge's `comparisons.md`. Preserve the current fallback bundles.

Last verified standings evidence is the supplied screenshots and local submission records. Plankton was third at 0.57712 against 0.63536. Noisy Tongues was tenth at 0.58999 against 0.77700. Kaggle's leaderboard API required authentication and the public scoreboard failed to load through web research. Check the official live standings when authenticated. Target the live leader plus 0.05. The screenshot-based targets are 0.68536 and 0.82700.
