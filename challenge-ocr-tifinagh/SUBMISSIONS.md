# Kaggle submissions — team bsbsnaw

| # | Kaggle ref | Time (UTC) | CSV | Bundle ZIP sha256 | Status | Public |
|---|---|---|---|---|---|---|
| 1 | 60097819 | 2026-12-19 06:24 | `runs/cand_augb_e8_r3/submission.csv` (R3, empties left blank; sha `d3286306…dddb5`) | `77bcf85d…0303` | **ERROR: "Submission contains null values"**. It did not count: 4 remained afterwards. Its description was later changed to "hey" outside this session. | none |
| 2 | 60099132 | 2026-12-19 07:04 | `runs/cand_augb_e8_r3f/submission.csv` (R3 + `FILL_EMPTY`; sha `ffccc0fc79423953a8a37257b5aebdc8355d58eb3d192eb916e659ec870a93ad`) | `32da77ec913f0dd02c8b12365378d759b9873faa83b4a4f9b5588cab905c0761` (`runs/bundles/cand_augb_e8_r3f.zip`) | COMPLETE | **0.41609** |
| 3 | 60103841 | 2026-12-19 08:56 | `runs/cand_e8_r4/submission.csv` (aug_b e8 + R4 detected-line views; sha `d809f833…2586`) | `670a34fb7acd563cb4c024fe1f4f96f79bc3b29b4fc2c23049674e6edef495d0` (`runs/bundles/cand_e8_r4.zip`) | COMPLETE | **0.37541** |
| 4 | 60105088 | 2026-12-19 09:26 | `runs/cand_ftf3_r4/submission.csv` (ft_faint e3 + R4; sha `efcbebcf…0cc4`) | `3790e6b33abc74af6e7d5165be7988480e10cb1433ab069add27f6863c73553d` (`runs/bundles/cand_ftf3_r4.zip`) | COMPLETE | **0.37043** |
| 5 | 60107033 | 2026-12-19 10:11 | `runs/cand_ftf2_r4/submission.csv` (ft_faint2 e2 + R4; sha `aee6bae8…f507`) | `ffe3d04592ab7f786410407de097a5dc35084f8e3487989ef091a2dc999e4759` (`runs/bundles/cand_ftf2_r4.zip`) | COMPLETE | **0.37204** |

## Public leaderboard at 07:05 UTC (lower is better)

| Rank | Team | Score |
|---:|---|---:|
| 1 | Overfeeters | 0.22477 |
| 2 | L0_S13NT0 | 0.30909 |
| 3 | b0r4k4 | 0.38002 |
| **4** | **bsbsnaw (us)** | **0.41609** |
| 5 | SQRT(9) | 0.43560 |
| 6 | spooka | 0.44876 |

## Reading the score

- Public 0.416 is far worse than every local proxy: clean 0.012, stress dev 0.063, external clean 0.295.
- The test set is much harder than our dev mixes. 63% of test images have width/height ≤ 3.5 (likely multi-line or tall), and our multi-line dev error is about 0.50.
- The gap to first place is most likely multi-line segmentation (HANDOFF.md section 5.1), plus 250 unreadable or empty images.
- Remember to select 2 final submissions on Kaggle before the deadline.

## Replay verification of the submitted bundle (`runs/replay_augb_e8_r3f/out/report.json`)

Full (1,065 s), shuffled (1,212 s) and physically halved (474 s) replays from the unzipped `cand_augb_e8_r3f.zip`: exact ID sets, request order kept, **0 mismatches** against the frozen CSV, 0 empty rows. These times were measured while another job shared the CPU.

## R4 (08:56 UTC submission)

- R4 = R3 plus two detected-line views. `tools/line_detect.py` estimates skew from the projection profile and cuts line bands. Each crop goes through `rescue.preprocess` (v1 and v3 configs), and the strips are joined. The confidence selector then picks one view per image.
- Paired against R3 with aug_b e8 weights: dev hard 0.4991 to 0.4263 (CI -0.086 to -0.060), dev faint 0.6321 to 0.5732 (CI -0.070 to -0.048), clean +0.0004 (CI includes 0), stress dev +0.0009 (CI includes 0).
- Quick replay of `cand_e8_r4.zip`: 800 test IDs, shuffled, physically partial folder, 0 mismatches against the frozen CSV (`runs/qreplay_e8_r4/report.json`). Full-set replay not run (45 min per pass).
- Leaderboard at 08:57 UTC: Overfeeters 0.17034, L0_S13NT0 0.30909, bsbsnaw 0.37541, b0r4k4 0.38002.
- Next candidate: `runs/ft_faint/epoch3` (aug_b e8 fine-tuned 3 epochs with 45% faint-contrast stacked items, `train_aug.py --faint 0.45`) + R4. Against e8 + R4: dev faint -0.0070 (CI -0.010 to -0.004), dev hard -0.0037 (CI -0.007 to -0.001). Clean not checked.

## Final round (09:26 to 10:20 UTC)

- ft_faint e3 + R4 scored 0.37043 public. Quick replay of its bundle: 800 IDs, 0 mismatches.
- ft_faint2 e2 (2 more epochs from e3, faint 0.6) + R4 scored 0.37204 public. Against e3 + R4: dev hard -0.0054 (CI -0.009 to -0.002), dev faint -0.0036 (CI -0.007 to 0.000). Quick replay: 400 IDs, 0 mismatches.
- ft_faint3 (1 more epoch from faint2): dev hard +0.0017 against faint2 (CI includes 0). Not submitted. The fine-tune has plateaued.
- Recommended finals: 60105088 (e3 + R4) and 60107033 (faint2 + R4).
- Leaderboard at 10:16 UTC: Overfeeters 0.17034, L0_S13NT0 0.30909, bsbsnaw 0.37043 (3rd), b0r4k4 0.38002.
- Note: the `cand_ftf3_r4.zip` bundle's train.sh ends at stage 4 (ft_faint). The `cand_ftf2_r4.zip` bundle's train.sh adds stage 5 (ft_faint2).
