# Temporal modulation diagnostic

Run from Challenge 4 with `python -I experiments/colab_signal/modulation.py`. The run used all 3,113 grouped training clips and completed with exit code 0. It used no GPU or test data.

The control uses 16 per-clip spectral features. The second arm adds relative Welch energy in seven modulation-frequency bands across eight mel-band groups. Both use fold-local standardization and logistic regression with fixed C = 0.1 and seed 42. Each head receives a fixed 15% category blend weight. The baseline is S7c with weighted F1 of 0.704248.

| Arm | Standalone category F1 | Blend delta over S7c | Folds improved | Bootstrap P(gain) | Delta without 29 rare groups |
| --- | ---: | ---: | ---: | ---: | ---: |
| Spectral | 0.107606 | -0.025492 | 1/5 | 0.040 | +0.025336 |
| Spectral + modulation | 0.173412 | -0.001421 | 1/5 | 0.436 | +0.000167 |

The new features improved the weak control but did not improve S7c. The only positive fold delta for the modulation blend was +0.025861 on fold 4. The other four fold deltas were negative. No bundle or test predictions were created.
