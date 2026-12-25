# Rare-language spoken LID trained from scratch on tiny, imbalanced data

Context assumed: about 1450 Arabic, 1060 English and 580 French clips, but only 9 Spanish and 5 Zulu. The rare classes come from 4–6 distinct source videos. The audio is noisy YouTube-style speech at 16 kHz. Current from-scratch x-vector/TDNN models score F1 ≈ 0.93 on the big three, 0.36 on Spanish and 0 on Zulu. Rule: no pretrained weights and no external data. Kaggle content was deliberately not consulted.

Coverage: 9 primary sources fully or partly read (Snyder et al. 2018 x-vector LID; Rouas et al. 2005 rhythm LID; Miller & Elsner 2017 click detection; Lonergan et al. 2023 Irish DID), plus abstracts and snippets for the others. Several numeric claims I looked for could not be verified; they are listed under Gaps instead of being stated.

## Q1. Which from-scratch architectures and front ends work best with very little data, and why?

### Takeaway
No source showed an x-vector or ECAPA trained from scratch working well on a few recordings per class. The from-scratch evidence that does exist points to three things:
- A small embedding network trained on 2–4 s crops with heavy augmentation.
- Classification by a simple generative back-end (whiten → length-norm → LDA → Gaussian classifier) instead of the network's softmax.
- Optional low-dimensional prosodic/rhythm GMMs, which were trained on very few speakers but only separate rhythm classes reliably, not languages within a class.

### Cited Findings
- **x-vector recipe (JHU, LRE17):**
  - TDNN with 5 frame layers (context up to 15 frames), statistics pooling (mean + std of 1500-d) and two 512-d segment layers. The models studied have 4.2–4.6 M parameters.
  - Training examples are 2–4 s chunks cut from the recordings.
  - Features are 23 MFCCs (25 ms), mean-normalised over a 3 s sliding window, with energy-based removal of non-speech.
  - [Snyder et al., Odyssey 2018](https://danielpovey.com/files/2018_odyssey_xvector_lid.pdf)
- **Plain-MFCC x-vector vs i-vector:** the MFCC-only x-vector reached Cprimary 0.206, about the same as the i-vector senone system (0.205). Bottleneck features from an ASR DNN improved this by 21%, and multilingual bottleneck features by 32% (0.140). Bottleneck features need a separately trained ASR network and transcribed data, so they are probably not allowed under "no external data / no pretrained". [Snyder et al. 2018](https://danielpovey.com/files/2018_odyssey_xvector_lid.pdf)
- **Embedding + Gaussian back-end vs direct softmax:**
  - Embeddings fed to a Gaussian classifier gave Cprimary 0.140; the DNN used directly as a classifier gave 0.206.
  - The gap was largest on the VAST (video) subset, which had little training data: 0.149 vs 0.256.
  - The authors write that the direct system "appears to suffer from the limited amount of VAST training data".
  - [Snyder et al. 2018](https://danielpovey.com/files/2018_odyssey_xvector_lid.pdf)
- **Embeddings allow adding classes without retraining:** the paper has a section titled "Adding New Languages without Retraining" (6.5), where new languages are added at the back-end. [Snyder et al. 2018](https://danielpovey.com/files/2018_odyssey_xvector_lid.pdf)
- **ECAPA-TDNN from scratch, even with a lot of data:**
  - Irish dialect ID (3 classes, balanced, about 136 h of training): 64% accuracy from scratch vs 73% when initialised from VoxLingua107. Pretraining is not allowed for us; the number shows how much data from-scratch ECAPA needs.
  - [Lonergan et al. 2023](https://arxiv.org/pdf/2307.07436) (accuracy figures from the search summary of the same paper; the abstract confirms 73% for the best pretrained ECAPA)
- **Small classifiers for small data:** an Idiap ICASSP 2024 paper notes that Transformers and ECAPA-TDNN outperform linear classifiers "when there is sufficient data". With limited classes and data, classifiers with fewer parameters may be preferred. [Prasad et al., ICASSP 2024](https://publications.idiap.ch/attachments/papers/2024/Prasad_ICASSP2024_2024.pdf) (search snippet)
- **Classic i-vector back-end:** LDA, then cosine distance or logistic regression, on fixed-length embeddings. [Lonergan et al. 2023, §3](https://arxiv.org/pdf/2307.07436)
- **Rhythm-only GMM LID (Rouas et al. 2005):**
  - Data: MULTEXT read speech, seven languages, only 8 speakers per language (4 for Japanese).
  - Method: pseudo-syllables (.CⁿV.) are segmented with a vowel detector, and per-language GMMs are trained on consonant-cluster duration, vowel duration and cluster complexity.
  - Results: 86 ± 6% for rhythm class (stress-, syllable- or mora-timed; 16 Gaussians) and 67 ± 8% for 7-way LID on 21 s utterances (8 Gaussians). A standard acoustic GMM got 88 ± 5% on the same 7-way task.
  - [Rouas et al., Speech Communication 2005](https://www.labri.fr/perso/rouas/Papers/Journals/SpeechCommunication.pdf)
- **Rhythm features cannot separate Spanish from French:** in the 7-language confusion matrix, Spanish was right 6/20 times, and 8/20 Spanish files were labelled French. The authors attribute weaker results partly to the small training set: "only eight speakers per language". [Rouas et al. 2005](https://www.labri.fr/perso/rouas/Papers/Journals/SpeechCommunication.pdf)
- **How vowels are found without transcripts:** "Forward–Backward Divergence" statistical segmentation finds abrupt spectral changes (short burst/transient segments vs longer steady segments). Speech activity detection removes long pauses, and a vowel detector picks vowel segments, which anchor the CⁿV parsing. It is "language and speaker independent", with no labelled data needed. [Rouas et al. 2005](https://www.labri.fr/perso/rouas/Papers/Journals/SpeechCommunication.pdf)
- **Adding vowel-interval features to rhythm metrics:** on 11-way language classification, adding Tepperman & Nava's GVI features to baseline rhythm metrics improved accuracy by up to 12% absolute. [Tepperman & Nava, Interspeech 2011](https://www.isca-archive.org/interspeech_2011/tepperman11_interspeech.pdf) (search snippet)

### Inferences
- With 5–9 clips, the network's own softmax row for Zulu or Spanish is trained on almost nothing and gets crushed by the prior. The Snyder result (direct softmax much worse than embedding + Gaussian back-end, especially for the data-poor VAST domain) is the closest published analogue.
- The concrete step: train the TDNN on all data, extract embeddings, then classify with LDA + a shared-covariance Gaussian. The shared covariance comes from the big classes, so a 5-sample class only needs to estimate a mean.
- Rhythm/pseudo-syllable features are cheap and low-dimensional, which suits few samples. But Rouas shows they confuse syllable-timed languages, so they cannot separate Spanish from French, the exact confusion we need to fix. They may help Zulu (Bantu, open CV syllables) vs English and Arabic, but that is untested.

### Gaps
- I found no published from-scratch LID result with fewer than 10 recordings per language. Every number above has orders of magnitude more data (MULTEXT: 8 speakers per language; LRE17: about 18k segments).
- I could not verify a head-to-head of GMM-UBM, i-vector, x-vector and ECAPA trained from scratch on a tiny corpus.

## Q2. Few-shot and long-tail techniques: sampling, short-crop training, voting, one-vs-rest, prototypes, open set

### Takeaway
The strongest documented recipe is **decoupling**: learn the representation with normal (instance-balanced) sampling, then re-balance only the classifier (class-balanced re-training, weight normalisation, or nearest class mean). There is a speech-LID version of it (WADCL, Interspeech 2021). Short-crop training (2–4 s) is the standard way to multiply samples. Few-shot enrolment with only 5 utterances per language works well in LID, but only with pretrained embeddings.

### Cited Findings
- **Decoupling (Kang et al., ICLR 2020):** "data imbalance might not be an issue in learning high-quality representations". Strong long-tail results come from instance-balanced representation learning plus adjusting only the classifier. Re-training the classifier with class-balanced sampling, or simple classifier weight normalisation, both help tail classes without changing the feature extractor. [Kang et al. 2020, arXiv:1910.09217](https://arxiv.org/abs/1910.09217)
- **WADCL, the LID-specific version:**
  - The system is split into a front-end feature extractor and a back-end classifier, trained alternately with different sampling schemes.
  - A weight moving average along the SGD trajectory offsets re-sampling side effects.
  - Reported as "significant" gains over state-of-the-art x-vector LID on a long-tailed language dataset. The abstract page gives no numbers.
  - [Wang et al., Interspeech 2021](https://www.isca-archive.org/interspeech_2021/wang21o_interspeech.html)
- **Short-crop training:** x-vector LID trains on 2–4 s chunks cut from longer recordings. Test performance degrades for short segments (3 s: 0.169, 10 s: 0.135, 30 s: 0.061 Cprimary for the x-vector system). Longer test evidence (pooled over a whole clip) is far more reliable. [Snyder et al. 2018](https://danielpovey.com/files/2018_odyssey_xvector_lid.pdf)
- **Five-utterance enrolment (pretrained only):** with pretrained embeddings, five enrolment utterances per language gave EER below 1% on noisy, cross-channel test sets (TalTech OLR 2021). **Flag: this needs pretraining and is not allowed here.** It shows only that a few-shot nearest-class / enrolment back-end works once the embedding space is good. [Alumäe & Kukk, OLR 2021](https://arxiv.org/pdf/2205.07083) (search snippet)
- **Prototypes from one example:** prototypical networks generalised to new spoken words from one support example (PLiX, keyword spotting, not LID; uses large multilingual training data). [PLiX, arXiv:2305.03058](https://ar5iv.labs.arxiv.org/html/2305.03058) (search snippet)

### Inferences
- **Concrete pipeline (inference, untested on this data):**
  1. Train the TDNN with ordinary sampling on all data, possibly as an auxiliary task with crop-level labels.
  2. Freeze it.
  3. Fit the back-end with class-balanced data, using an LDA/Gaussian or nearest-class-mean classifier on length-normalised embeddings.
  4. For the rare classes, compute class means over many crops and augmented copies, not over 5 clip-level vectors.
- **Crop counts:** a 30 s Zulu clip cut into 3 s crops with 50% overlap gives about 19 crops. Five clips with ×6 augmentation give about 570 training embeddings. That is still only 5 independent sources, so it does not fix video-identity bias.
- **Clip-level decisions:** average the log-likelihoods (or LDA-space embeddings) over all crops, rather than majority-voting crop decisions. The duration results above suggest pooled evidence over longer spans is much more reliable. This is an inference; I found no source comparing voting vs averaging directly.
- **Video-identity risk:** with 4–6 source videos per rare class, the model can learn the channel or speaker of those videos. Validation must be grouped by source video (leave-one-video-out); otherwise rare-class F1 estimates will be badly inflated. This follows from the data description, not from a cited study.

### Gaps
- No quantitative LID numbers found for one-vs-rest detectors, logit adjustment or focal loss on extreme tails (5–9 samples).
- No source found on open-set rejection tuned for a 5-sample class.
- The WADCL numbers are not in the abstract; the full PDF (doi:10.21437/Interspeech.2021-776) was not read.

## Q3. Language-specific cues usable without transcripts: Zulu clicks, Spanish vs English rhythm, vowels

### Takeaway
Clicks are loud, short (<20 ms), high-centre-of-gravity transients, and a simple rule-based detector finds them without transcripts, with about 53–68% F in clean field recordings. A "clicks per second of speech" feature could be a strong Zulu cue, but in fluent and quiet speech clicks are reduced and detection drops. Rhythm metrics separate stress-timed English from syllable-timed Spanish/French, but not Spanish from French.

### Cited Findings
- **Rule-based click detector (Miller & Elsner 2017, Mangetti Dune !Xung folktales, about 45 min, 2 speakers):**
  - Scan in 1 ms frames. A frame is a candidate if raw amplitude > 0.3 Pa and spectral centre of gravity > 1500 Hz.
  - A run of consecutive candidate frames shorter than 20 ms is labelled a click.
  - For the quiet speaker, the settings were COG > 1000 Hz and up to 25 ms. Parameters were "tuned impressionistically".
  - Adding a relative-amplitude check (louder than the frame 15 ms earlier) raised precision at the cost of recall.
  - [Miller & Elsner, ComputEL-2 2017](https://aclanthology.org/W17-0115.pdf)
- **Click detection results** (a detection counts if within 10 ms of a true click):

  | Speaker | Clicks | Precision | Recall | F |
  |---|---|---|---|---|
  | BG story 1 | 180 | 66.8 | 61.6 | 64.2 |
  | BG story 2 | 202 | 65.3 | 70.8 | 67.9 |
  | Quiet elderly speaker MK | 250 | 38.1 | 17.6 | 24.1 |
  | All | 632 | 59.6 | 47.2 | 52.7 |

  [Miller & Elsner 2017](https://aclanthology.org/W17-0115.pdf)
- **Clicks reduce in fluent speech:** LDA on four acoustic features (burst duration, rise time, centre of gravity, relative burst amplitude) classified click types at 75% on lab speech vs 54% on folktales. In general, spectral cues discriminated better than amplitude measures. [Miller & Elsner 2017](https://aclanthology.org/W17-0115.pdf)
- **Earlier click classification:** spectral moments of the click burst gave low error for alveolar clicks (2.6%) but high error for lateral (93%) and palatal (67%) clicks, on isolated productions (Bantu language Yeyi). [Fulop et al. 2004, cited in Miller & Elsner 2017](https://aclanthology.org/W17-0115.pdf)
- **How common clicks are:** about 15% of Xhosa and Zulu words are often estimated to contain clicks. [Wikipedia: Click consonant](https://www.Wikipedia.org/wiki/Click_language) (secondary source; treat as approximate)
- **Xhosa click acoustics:** studied by Sands (1991, burst spectra of three front closures) and Johnson (1992). [Sands, ICPhS 1991](https://www.coli.uni-saarland.de/Phonetics/icphs/ICPhS1991/12_ICPhS_1991_Vol_4/p12.4_130.pdf) (not read in full)
- **Rhythm metrics:**
  - Ramus et al. (1999): %V (vocalic proportion), ΔV and ΔC (standard deviations of vocalic and consonantal intervals).
  - Also VarcoC/VarcoV and rPVI/nPVI, all implemented in the R package `rhythm.metrics`.
  - [rhythm.metrics CRAN docs](https://ftp.fau.de/cran/web/packages/rhythm.metrics/rhythm.metrics.pdf); [Tepperman & Nava 2011](https://www.isca-archive.org/interspeech_2011/tepperman11_interspeech.pdf)
- **Rhythm metrics are fragile:**
  - Automatic segmentation for them is error-prone; fast automatic algorithms "have been shown to be very error prone". [UCL paper](https://discovery.ucl.ac.uk/id/eprint/15122/1/15122.pdf) (search snippet)
  - For non-native speech, the best SVM using %V, ΔV, VarcoV and nPVI-V reached 67% accuracy. [Lai et al. 2012](https://www.cstr.ed.ac.uk/downloads/publications/2013/laiEtAl2012rhythm.pdf) (search snippet)
  - Rouas's automatic rhythm system put French, Spanish and Italian (syllable-timed) apart from English and German (stress-timed) with 80–92% per-class accuracy, but confused Spanish with French. [Rouas et al. 2005](https://www.labri.fr/perso/rouas/Papers/Journals/SpeechCommunication.pdf)

### Inferences
- **Click-rate feature for Zulu (inference, untested):** a hand-built "click rate" (detections per second of voiced speech, using the 1 ms / COG > 1500 Hz / <20 ms rule on the 16 kHz signal) could separate Zulu from Arabic, English, French and Spanish. It is a few lines of numpy and needs no training data.
- **Risk:** YouTube noise (claps, plosives, music transients, codec artefacts) will cause false alarms. The detector should be gated by voice activity and require a vowel-like onset right after the burst. Its value should be checked on the big classes first, to confirm their click rate is low.
- **Spanish vs French:** rhythm will not help. Cues have to be segmental (vowel inventory: Spanish has 5 vowels, French has nasal and front-rounded vowels) or spectral, which the TDNN must learn. With 9 Spanish clips, the back-end approach in Q1/Q2 matters more than new features.

### Gaps
- I found no published automatic click detector evaluated on Zulu or Xhosa connected speech, or on noisy broadcast/YouTube audio.
- No published LID system using click rate as a feature was found.
- No quantitative vowel-inventory-based LID cue without transcripts was found.
- The 11-language South African LID work (Lwazi/NCHLT, Henselmans & Niesler PRASA 2013) is phonotactic/phoneme-recogniser-based and needs transcribed data, so it is not usable here. [Henselmans et al. 2013](https://www.dsp.sun.ac.za/~trn/reports/henselmans+vanleeuwen+niesler_lid_prasa13.pdf) (not read in full)

## Q4. Augmentation that matters for from-scratch LID

### Takeaway
In LRE17, augmenting the x-vector training data cut Cprimary from 0.166 to 0.140, about 16% relative. The authors attribute this both to more data and to robustness to degraded audio. The standard ×6 recipe is speed perturbation 0.9/1.1, added music, added noise and simulated reverberation. The back-end additionally used codec simulation, babble and low-frequency modulated noise.

### Cited Findings
- **Effect size:** without network-training augmentation Cprimary was 0.166 overall (MLS14 0.152, VAST 0.179); with it, 0.140 (0.130 / 0.149). "Removing augmentation significantly degrades performance", likely because it increases "the limited amount of training data" and improves robustness to degraded audio. [Snyder et al. 2018](https://danielpovey.com/files/2018_odyssey_xvector_lid.pdf)
- **Recipe (×6: original + 5 augmented copies, each randomly one of):**
  - Speed 0.9 or 1.1.
  - Music from MUSAN at 5–15 dB SNR.
  - MUSAN noises added every second at 0–15 dB SNR.
  - Simulated room-impulse-response reverberation.
  - [Snyder et al. 2018](https://danielpovey.com/files/2018_odyssey_xvector_lid.pdf)
- **Back-end augmentation:** also simulated GSM-AMR phone encoding, babble noise (from Fisher) and synthetic low-frequency modulated noise. [Snyder et al. 2018](https://danielpovey.com/files/2018_odyssey_xvector_lid.pdf)
- **SpecAugment settings:** commonly used low-resource ASR baselines are SpecAugment F = 30, T = 40 plus speed perturbation 0.9/1.1. That is ASR, not LID. [Damania et al., Interspeech 2022](https://www.isca-archive.org/interspeech_2022/damania22_interspeech.pdf) (search snippet)

### Inferences
- **External data:** MUSAN and simulated RIR sets are external datasets and are probably disallowed. Rule-compliant substitutes:
  - Noise generated in code (white, pink, brown).
  - Noise-only and music-only segments cut from the training clips themselves (VAD gaps).
  - Synthetic exponential-decay RIRs.
  - Codec round-trips (μ-law, low-pass or band-limit, MP3/OGG if a library encoder counts as allowed).
  - Gain changes, SpecAugment.
- **Cross-class mixing for rare classes (untested):** adding background from Arabic, English and French videos under Zulu/Spanish speech is a cheap form of channel randomisation. It may reduce the network's ability to recognise rare classes by their few videos' channel signature.
- **Speed perturbation:** factors 0.9/1.1 change apparent speaking rate and formants. Very wide ranges might distort rhythm cues, and no source quantified that.

### Gaps
- I found no LID-specific ablation isolating SpecAugment, speed perturbation or mixup, and no figures for the effect on rare classes specifically. The Anuvani-LID paper reportedly ablates these, but its numbers were not retrieved. [Anuvani-LID](https://arxiv.org/pdf/2610.20263)

## Q5. Score calibration and back-end tricks (LDA/PLDA, logistic regression, normalisation)

### Takeaway
The best-documented LID back-end is: whitening, then length normalisation, then LDA, then a discriminatively trained Gaussian classifier, with weighted score fusion across systems. It clearly beats the network's softmax when a domain or class has little data.

### Cited Findings
- **JHU LRE17 back-end:**
  - Embeddings are whitened, length-normalised, reduced with LDA, and classified with a discriminatively trained Gaussian classifier.
  - Fusion learns one weight per system and averages weighted scores.
  - The back-end is trained on augmented data, with a held-out portion for fusion.
  - Training recordings are segmented into 3–60 s for the back-end.
  - [Snyder et al. 2018](https://danielpovey.com/files/2018_odyssey_xvector_lid.pdf)
- **Fusion gains:** fusing x-vector and i-vector systems improved Cprimary from 0.163 (best single) to 0.144–0.150. [Snyder et al. 2018](https://danielpovey.com/files/2018_odyssey_xvector_lid.pdf)
- **Gaussian linear classifier:** described as a common LID back-end on which i-vector systems reach state-of-the-art performance. [Search results on Odyssey 2018 LID papers](https://fit.vut.cz/research/group/speech/public/publi/2018/lozano_odyssey2018_42.pdf) (snippet only)
- **Classifier weight normalisation (long-tail vision):** normalising classifier weights (τ-normalisation) is a simple, effective long-tail fix. [Kang et al. 2020](https://arxiv.org/abs/1910.09217) (search snippet)

### Inferences
- **Why the Gaussian back-end suits 5-sample classes:** a shared-covariance (LDA-style) Gaussian back-end only needs a mean per class, and the 5-sample class borrows covariance from the 3000 big-class samples. This is the most data-efficient choice for Zulu/Spanish.
- **Bias term to optimise F1:** after the back-end, add a per-class log-prior offset tuned on grouped (per-video) cross-validation. This is logit adjustment / threshold moving. Under macro or per-class F1, a rare class usually needs a positive bias relative to its training prior.
- **What to avoid:** full PLDA or per-class covariances for 5–9 samples will overfit. Logistic-regression calibration fitted on 5 positives will be unstable unless heavily regularised.

### Gaps
- No quantitative comparison found of PLDA vs Gaussian vs cosine/NCM back-ends for a class with fewer than 10 recordings.
- No source found on score normalisation (s-norm, z-norm) specifically improving rare-language F1.
