# Plankton rules and validation

No official rule text was found locally. Verify the competition metric, pretrained model and external data permissions, test-time processing and submission requirements before relying on an approach. Existing cached features do not establish eligibility.

## Official challenge rules (Kaggle Rules tab, read 2026-12-18)

Summarised by Claude Code from the organizer's Rules tab; re-check the tab before submitting.

- **No pretrained models.** Train 100% from scratch on the provided `train/` images. No pretrained checkpoints, external weights, LLM/VLM APIs or distillation from external models.
- **Parameter limit ≤ 5,000,000** for the model(s) producing predictions: all weights and buffers combined; ensembles add up.
- **Training data:** provided training images only; no external images or labels.
- **Each test image on its own:** inference one image at a time. No training, clustering or pseudo-labelling on test, no test-time adaptation, no normalising or calibrating scores across the test set.
- **No hand labelling.**
- **Verification:** SHA-256 of the code + weights bundle goes in each submission description. `bundle.zip` holds `train.sh` (DATA_DIR, OUT_DIR, SEED; trains from scratch offline, writes `.safetensors`), `predict.sh` (DATA_DIR, TEST_CSV, WEIGHTS_DIR, OUT_CSV; must reproduce the CSV with shuffled IDs and with half the test images), `weights/` (`.safetensors` only; no pickles, no data tables), and all sources. Mentors re-run `train.sh` twice offline. A failed check disqualifies.

Consequences for this repo:

- Everything under `feats/` and `src/features.py`, `src/finetune_eval.py` with pretrained timm weights is **ineligible** for submission. Keep the results as reference only.
- Novelty thresholds may come only from training/validation data, never from test score distributions.
- A kNN memory bank of training embeddings stored in the weights is likely a "data table" and counts toward the parameter limit; treat kNN scorers as diagnostic unless a mentor approves them.

### Compliance decisions (mentor answer relayed by the user, 2026-12-18)

Mentor principle: anything the official rules neither forbid nor allow is permitted. Applied to the open questions:

- **Synthetic outliers (S4, S8): allowed.** Cross-class CutMix images are built only from `train/` images inside the training loop. No external data, no test images, no rule names them.
- **TTA: allowed.** 8 dihedral views of one test image, no information from other test images.
- **Fitted score statistics (rel_maha, maha, combo curves): judged allowed, keep a fallback.** "No data tables" is an explicit rule. Class means, shrunk precision matrices and 201-point score curves are aggregate model state, not per-sample rows, and they are counted toward 5M. A kNN bank of per-image embeddings remains excluded. Fallback with no fitted statistics: entropy or maxlogit with one scalar threshold (S8 entropy 0.512 against rel_maha 0.520).
