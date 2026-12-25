# Paste-ready prompt for opencode

Unzip `HnT_OCR_Tifinagh_handoff.zip` and open the extracted `Challenge OCR` folder in opencode. Then paste everything inside the fence below as the first message.

```text
You are taking over a Kaggle OCR competition project already in progress: "HnT Dha OCR: The Case of the Missing Tifinagh"
(slug hnt-ocr-the-case-of-the-missing-tifinagh). The deadline is 2026-12-19 12:00 CET (11:00 UTC).
If the deadline has passed, treat this as post-deadline research only and do not submit.

1. Read these files fully before doing anything else:
   - HANDOFF.md: current state, best model, what failed, where the remaining error is.
   - RULES.md: hard constraints. Follow them strictly.
   - README.md: task, data, metric, original baseline.
   - SUBMISSIONS.md: what has been submitted and the public score.
   - prompt.md: the full experiment log, with every number and decision. Long; skim headings, then read the newest entries at the end.

2. Set up the environment and data:
   - Python 3.11. Run `pip install -r requirements.txt`. PyTorch with CUDA is needed for training; CPU is enough for inference.
   - The competition images are NOT in this zip. Download them with the Kaggle CLI (your own Kaggle account must have joined the competition and accepted its rules):
       kaggle competitions download -c hnt-ocr-the-case-of-the-missing-tifinagh -p data
       python -m zipfile -e data/hnt-ocr-the-case-of-the-missing-tifinagh.zip data
   - Regenerate the frozen synthetic benchmarks. They are deterministic; check that `manifest_sha256` in data/stress/*_summary.json matches the copies in data/stress_manifests_reference/:
       python tools/stress.py --data data --out data/stress
       python tools/stress_hard.py --data data --out data/stress
       python tools/stress_faint.py --data data --out data/stress
   - Sanity check: regenerate the submitted CSV and confirm it is byte-identical to runs/cand_augb_e8_r3f/submission.csv:
       python infer.py --data data --test-csv data/sample_submission.csv --weights runs/aug_b/epoch8 --output runs/check.csv --recipe R3

3. Hard rules (details in RULES.md):
   - No pretrained weights. No external training data. That includes rendering text with outside fonts, unless the organizer rules otherwise in writing.
   - data/external/ (Tifinagh-OCR-39K) is evaluation-only. Never train or tune on it.
   - Never look for hidden test transcriptions. Use test images only for label-free diagnostics.
   - Every submission row needs non-empty text. Kaggle rejects empty cells as null values; infer.py already fills them with FILL_EMPTY.
   - Every candidate needs a verification bundle:
       a. Run tools/make_bundle.sh NAME WEIGHTS RECIPE.
       b. Unzip the bundle into a fresh folder.
       c. Run tools/replay.py (full, shuffled and physically halved). All three must show 0 mismatches against the frozen CSV.
       d. Put the ZIP's SHA-256 in the Kaggle submission description.
   - Do not submit to Kaggle without the owner's explicit OK. There are 5 submissions per day, and 2 must be selected as finals.

4. Way of working:
   - Compare each change against the frozen control (aug_b epoch 8 + R3) on identical image IDs. Use clean holdout, stress dev, dev hard and dev faint, plus the two external sets as an independent check.
   - Report weighted error, CER, WER, blanks, deletions and insertions, and paired deltas with bootstrap CIs. The scripts already exist: tools/score_r3.py, tools/ext_lines.py, tools/paired_recipes.py.
   - Keep the sealed set data/stress/final.csv untouched unless you are locking a final candidate.
   - Change one thing at a time. Log every experiment, with numbers and decisions, at the end of prompt.md.
   - On Windows, use Git Bash for the .sh scripts, not the WSL "bash" stub. tools/replay.py reads the REPLAY_BASH environment variable.

5. Highest-value next step (from HANDOFF.md section 5):
   - Fix multi-line segmentation at inference time.
   - On noisy, tilted multi-line images, the row-projection band finder in rescue.py merges the whole image into one band, which is squashed to 32 px. tools/triage_multiline.py and the images it names show this.
   - Try a band mask built after stronger denoising or a connected-component size filter, and/or deskew estimated from component geometry.
   - Add it as a new opt-in view or rescue key, so default preprocessing stays bit-identical.
   - Test it on dev hard and dev faint, and check that clean and stress dev do not regress. Promote it only with paired gains, then bundle and replay.
   - 63% of test images have width/height ≤ 3.5, so this is where most of the remaining error likely sits.

Start by reading the files in step 1. Then summarize the current state back to me in about 10 lines and propose your first experiment before running anything long.
```
