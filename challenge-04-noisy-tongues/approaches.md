# Noisy Tongues approaches

| ID | Candidate | Question |
|---|---|---|
| N1 | Raw mel and cepstral statistics with a shared neural network | What does the simplest existing pipeline achieve? |
| N2 | Same network with spectral-floor subtraction | Does denoising improve language recognition enough to offset category losses? |
| N3 | Denoised language predictions and raw category predictions | Can separate inputs retain useful background cues for categories? |

Follow [comparison/README.md](comparison/README.md) to reproduce N1 and N2. Test N3 on the same training folds. Repeat all candidates with shared train-only source proxy groups, fixed seeds and fold-local scaling. Check rare-label F1 and inference cost.

## submission_01

Selected for local packaging on 2026-12-18 by user request. Use grouped_03 log-mel language seeds 42/43 and grouped_01 DSP category seeds 42/43/44 without rare-class bias. [Verification and limitations](comparisons.md). No submission made.
