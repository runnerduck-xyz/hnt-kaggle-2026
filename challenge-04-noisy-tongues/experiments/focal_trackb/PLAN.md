# Track B focal loss registration
Seed 42 and 6,000 steps per fold, all five frozen grouped folds. Category cross-entropy with 0.05 smoothing is multiplied per clip by (1-p_true)^2 with gradients flowing through the multiplier. All-crop pooling and all other training settings follow trackb.py. Replace only mil_42 in the S7c blend. Score matched official OOF weighted F1, paired group bootstrap with 1,000 draws, five fold deltas and the delta without the 29 rare-category groups. Advance only for +0.010 pooled, P(gain) >= 0.85, at least four folds up and a positive gain without the 29 groups. No submission without explicit approval.

## Result

All five folds completed. Focal loss scored 0.704197 weighted OOF against S7c at 0.704248. The pooled delta was −0.000050, with three of five folds improving. Bootstrap P(gain) was 0.523. The delta excluding 29 rare-category groups was −0.002832. The candidate failed the gate. See [scorer output](RESULT.txt).
