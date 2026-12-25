# Audio Classification — Research and Inspiration

A curated reference list covering language recognition, audio tagging, noisy recordings, multi-label imbalance, and F1 evaluation. These are educational references, not external training data or pretrained weights.

## Rules reference

- [Hack&Train — Official Competition Rules and Verification](https://www.kaggle.com/competitions/hack-train-the-case-of-the-noisy-tongues-v2/rules). The competition bans pretrained files and external datasets, requires reproducible offline training from scratch, and restricts solution development to registered teammates. Confirm eligibility and permitted AI assistance with a mentor before using agents for competition work.

## 1. Language identification

- **[Language Identification Using Deep Convolutional Recurrent Neural Networks](https://arxiv.org/abs/1708.04811)** — Bartz et al., 2017. Studies CNN–recurrent architectures operating on speech spectrograms, including experiments under noisy conditions. [PDF](https://arxiv.org/pdf/1708.04811).
- **[Librosa: Feature extraction](https://librosa.org/doc/latest/feature.html)** — Reference for Mel spectrograms, MFCCs, spectral contrast, chroma, and related audio features.
- **[Librosa: MFCC documentation](https://librosa.org/doc/latest/generated/librosa.feature.mfcc.html)** — Reference for cepstral coefficients and their parameters.

## 2. Audio tagging and long recordings

- **[Weakly Labelled AudioSet Tagging with Attention Neural Networks](https://arxiv.org/abs/1903.00765)** — Kong et al., 2019. Explains attention pooling and multiple-instance learning when an entire clip is labeled but the timing of individual events is unknown. [PDF](https://arxiv.org/pdf/1903.00765).
- **[Freesound Audio Tagging 2019 — Second-place solution](https://www.kaggle.com/competitions/freesound-audio-tagging-2019/writeups/the-art-of-ensemble-2nd-place-solution)** — Published historical competition write-up discussing log-Mel representations, statistical features, and ensembles. Its original evaluation metric differs from macro-F1.
- **[Freesound solution repository](https://github.com/qrfaction/2nd-Freesound-Audio-Tagging-2019)** — Public companion implementation for studying the historical approach. The original competition's data and training permissions do not transfer to other competitions.

## 3. Noisy audio and signal representation

- **[Per-Channel Energy Normalization: Why and How](https://ieeexplore.ieee.org/document/8514023)** — Lostanlen et al. Studies adaptive normalization for acoustic recognition in heterogeneous noisy environments.
- **[Librosa: PCEN](https://librosa.org/doc/latest/generated/librosa.pcen.html)** — Technical documentation for per-channel energy normalization.
- **[SpecAugment: A Simple Data Augmentation Method for Automatic Speech Recognition](https://arxiv.org/abs/1904.08779)** — Park et al., 2019. Describes spectrogram time and frequency masking. [PDF](https://arxiv.org/pdf/1904.08779). Results are for speech recognition, not direct evidence of gains in every classification task.

## 4. Multi-label learning and imbalance

- **[Asymmetric Loss for Multi-Label Classification](https://arxiv.org/abs/2009.14119)** — Ridnik et al., 2021. Addresses imbalance between positive and negative labels through distinct loss modulation. [Paper PDF](https://arxiv.org/pdf/2009.14119) · [Official implementation](https://github.com/Alibaba-MIIL/ASL).
- **[Weighted Asymmetric Loss for Multi-Label Text Classification on Imbalanced Data](https://www.jstage.jst.go.jp/article/jnlp/31/3/31_1166/_article/-char/en)** — Yasuda et al., 2024. Studies long-tail multi-label distributions and label-frequency weighting. Its experimental domain is text classification.

## 5. Evaluation, validation, and macro-F1

- **[Thresholding Classifiers to Maximize F1 Score](https://arxiv.org/abs/1402.1892)** — Lipton et al., 2014. Explains the relationship between classifier scores, decision thresholds, class prevalence, and F1. [PDF](https://arxiv.org/pdf/1402.1892).
- **[Iterative Stratification](https://github.com/trent-b/iterative-stratification)** — Implementation based on the work of Sechidis et al. for multilabel cross-validation and stratified splits.
- **[Scikit-learn: F1 score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html)** — Definitions and implementation details for macro, micro, weighted, and multilabel F1.

