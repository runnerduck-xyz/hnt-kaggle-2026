# Audio-only topic/genre classification of speech-dominated web video (from scratch)

Context: about 3,100 clips cut from about 600 source videos, 12 imbalanced YouTube-style categories (largest 1651 clips, smallest 4). Current systems: a DSP-descriptor MLP at macro-F1 about 0.57, a MIL-attention residual TDNN at about 0.49, and their blend at about 0.60. Every method below is checked against the rules: no pretrained models, no ASR, no external data.

## 1. Which acoustic cues predict video genre/topic without words, and what published audio-only numbers exist?

### Takeaway
Published audio-only genre work (TV and web video, 5–8 genres) finds three things:
- **Spectral features (MFCC/PLP) are the strongest single group.** Session/channel compensation makes them much stronger.
- **Long-term background and structure cues add complementary signal.** These cues are music, applause, laughter, speaker-turn density, energy/ZCR instability, and a rupture rate. They also generalize better to unseen shows.
- **Web video is much harder than TV.** One system's audio-only accuracy falls from about 96% on TV to about 70% on YouTube (7 genres).

None of these papers covers fine YouTube topic categories such as education vs science_technology vs people_blogs. No source tests audio-only on categories that close together.

### Cited Findings
**Rouvier, Linarès, Matrouf, Interspeech 2009** ([PDF](https://www.isca-archive.org/interspeech_2009/rouvier09b_interspeech.pdf))
- **Data:** 1,200 Dailymotion/YouTube videos, 2–5 min each, 5 balanced genres (news, movies, cartoons, music, commercials), 1,000 train / 200 test, all in French.
- **Acoustic-space features (GMM, 512 mixtures):**
  - MFCC: 52% (5-genre)
  - PLP: 76%
  - Factor analysis (FA) compensates session/recording variability (supervector m = m + D·y_genre + U·x_session; the U·x term is discarded at test): FA-MFCC 83%, FA-PLP 86%.
  - So removing per-recording "session" variability cut error by about 29% relative ([same](https://www.isca-archive.org/interspeech_2009/rouvier09b_interspeech.pdf)).
- **Interactivity features:** speaker-turn density, number of speakers, and main-speaker speaking time, taken from a diarization pipeline (speech / speech-over-music / music Viterbi segmentation, then BIC clustering).
  - Alone: 64%.
  - Added to acoustic space: 86% → 88%, with large gains on commercials (0.56 → 0.85) ([same](https://www.isca-archive.org/interspeech_2009/rouvier09b_interspeech.pdf)).
- **Acoustic-instability features:** 5 descriptors — mean and variance of short-term energy (normalized by the document's max energy), mean and variance of ZCR, and the density of BIC acoustic "ruptures" (single-Gaussian split test in 30 ms windows, counted per unit time).
  - Alone: 55%.
  - Added on top of everything else: 88% → 91%, about 25% relative error reduction ([same](https://www.isca-archive.org/interspeech_2009/rouvier09b_interspeech.pdf)).
- **Speech-quality features (USES ASR, not allowed here):** ASR posterior, LM score, and phonetic entropy.
  - Alone: 56%, but 94% on news.
  - Added little ([same](https://www.isca-archive.org/interspeech_2009/rouvier09b_interspeech.pdf)).
- **Fusion:** Feature-level fusion (SVM on concatenated features) and model-level fusion (SVM on per-group GMM posteriors, trained with leave-one-out) both reached 91% ([same](https://www.isca-archive.org/interspeech_2009/rouvier09b_interspeech.pdf)).
- **Journal version** (Rouvier et al., IEEE/ACM TASLP 2015): best audio-only system 9% error rate on a web-video database; 6% with video features added ([HAL](https://hal.archives-ouvertes.fr/hal-01320230); [dblp](https://dblp.uni-trier.de/rec/journals/taslp/RouvierOLMML15.html)). Only the abstract was available; feature details are unverified.

**Saz, Doulaty, Hain, SLT 2014 — "background-tracking" features** ([arXiv 1509.04934](https://arxiv.org/pdf/1509.04934))
- **Data:** 332 BBC shows, 231 h, 8 genres (advice, children's, comedy, competition, documentary, drama, events, news). 285 shows train / 47 test.
- **Feature:** a 7-dimensional per-second vector giving the fraction of frames assigned to each of 7 background conditions (clean speech, classical music, contemporary music, applause, cocktail-party noise, traffic, wildlife).
- **Results:**
  - GMM: PLP 61.7%; background features 72.4%.
  - HMM (8 states): 78.7%.
  - SVM on GMM-mean supervectors: 80.9%, best at only 16 Gaussians.
  - HMM+SVM fusion: 83.0% ([same](https://arxiv.org/pdf/1509.04934)).
- **Method caveat:** the background labels come from CMLLR transforms inside an HMM ASR alignment against subtitles, so the exact method USES ASR and subtitles. The idea of a coarse per-second background-class occupancy profile is transferable to from-scratch training.
- **Per-genre F-measure:** SVM was better on advice, children's, events and news; HMM was better on comedy (about 92), competition and drama ([same](https://arxiv.org/pdf/1509.04934)).

**Ekenel, Semela, Stiefelhagen, AIEMPro 2010 — audio cues on TV vs YouTube** ([PDF](https://cvhci.iar.kit.edu/395.php))
- **Features:** 8th-order MFCC, F0, signal energy and ZCR on 20 ms windows. Two representations:
  - (a) a 22-dimensional mean+std vector over the whole video;
  - (b) a 10-component GMM fitted to 1 s mean/std statistics.
- **RAI TV** (262 programs, 7 genres): audio-only 96% with (a), 86.6% with (b) ([same](https://cvhci.iar.kit.edu/395.php)).
- **YouTube** (370 videos, about 40 h, same 7 genres, 6-fold): audio-only 70% (a) / 70.5% (b); visual-only 81.6%; combined 92.4%. MFCC was the best single audio cue (about 75%) and signal energy the worst (about 33%) ([same](https://cvhci.iar.kit.edu/395.php)).
- **Why YouTube is harder:** the authors trace the drop to content diversity, not low quality. Re-encoding RAI to low quality still gave 99.2% ([same](https://cvhci.iar.kit.edu/395.php)).

**Other reported numbers**
- Saz et al. summarize prior MFCC/GMM results: 86% (RAI), 78% (Quaero) and 58% (YouTube). Kim/Georgiou/Narayanan (ICASSP 2013) report 94% on whole RAI shows and 82% on segments as short as 6 s ([Saz et al. intro](https://arxiv.org/pdf/1509.04934)).
- Montagnuolo & Messina's multimodal MLP (262 RAI programs, 7 genres, 92% → 95%) used audio features including average speech rate and normalized durations of audio classes (silence, noise, speech, etc.) ([as described in Ekenel et al.](https://cvhci.iar.kit.edu/395.php)).
- BBC multi-genre (1,200 h, 8 genres): acoustic+text+metadata LDA → SVM reaches 98.6% genre accuracy. Broadcast metadata (time of day) gives most of the gain. The acoustic-only number was not in the abstract ([arXiv 1606.03333](https://www.arxiv.org/abs/1606.03333)).
- Podcast scripted-vs-spontaneous classification used eGeMAPS prosodic/voice features (pitch, loudness, MFCC, voiced/unvoiced segment durations) ([arXiv 2412.11896](https://arxiv.org/pdf/2412.11896)). That task is a "speaking style" axis, not genre.

### Inferences
- **Three complementary cue groups** for the 436-descriptor MLP, all buildable without pretrained models:
  - **(a) Spectral envelope statistics** (already present).
  - **(b) Long-term "structure" statistics:**
    - BIC/likelihood-ratio rupture rate;
    - energy and ZCR instability normalized by the clip's max energy;
    - the fraction of time in coarse states (silence / speech-like / music-like / broadband noise / applause-laughter-like bursts), found by unsupervised clustering of frames, e.g. k-means on 1 s mel statistics fitted on train only, then per-clip occupancy histograms;
    - transition rates between those states.
  - **(c) Turn-taking proxies:** change-point density, and the number of clusters from agglomerative clustering of 1–2 s MFCC-mean segments.
- **Rouvier's interactivity group helped the "mixed" genres most** (commercials, cartoons). By analogy, comedy, entertainment, people_blogs and film_animation are the most likely beneficiaries. Education, science_technology and howto are mostly single-speaker monologue and will stay confusable from acoustics alone.
- **Expect a low ceiling.** Coarse genres on YouTube reach only about 70% audio-only. Fine topic categories in a 12-way task should sit lower, which is consistent with the current macro-F1 of about 0.57–0.60.

### Gaps
- I found no published audio-only results on the actual YouTube category taxonomy (education, science_technology, people_blogs, …). All numbers are for coarse TV genres.
- I found no from-scratch quantitative study isolating laughter or applause detection, or speaking rate, as genre predictors. Evidence for these is indirect (Saz's applause/music backgrounds; Montagnuolo's speech rate).
- The full feature tables of the TASLP 2015 paper were not retrieved.

## 2. Architectures and pooling for clip-level labels from long audio, trained from scratch

### Takeaway
On small data, the receptive field and the pooling choice matter more than depth.
- **Receptive field:** CNNs with too large a receptive field overfit small audio datasets, and restricting it is an effective regularizer (CP-ResNet).
- **Pooling:** among weak-label (MIL) pooling functions, linear-softmax pooling beat attention in a direct comparison; attention produced more false positives.
- **Front-end:** PCEN (per-channel energy normalization) suppresses stationary background and channel effects relative to log-mel. No source quantifies it for genre.
- **Long-term statistics** beat short-frame features on broadcast genre and generalize better.

### Cited Findings
**Receptive-field regularization (Koutini et al.)**
- On smaller datasets, deep CNNs overfit heavily. Too small a receptive field underfits, too large overfits, and choosing it within a range regularizes ([arXiv 1907.01803](https://ar5iv.arxiv.org/html/1907.01803); [arXiv 2105.12395](https://arxiv.org/pdf/2105.12395)).
- Restricting the receptive field loses frequency information. Frequency-aware variants (FAResNet) address this ([arXiv 1909.02859](https://ar5iv.labs.arxiv.org/html/1909.02859)).
- CP-ResNet (about 4M parameters, receptive-field regularized) trained without pretraining reached 68.3% (TAU20, 10 s clips) to 71.4% with augmentation. The pretrained PaSST (85M) reached 75.7% ([arXiv 2305.07499](https://arxiv.org/html/2305.07499v2)).
- So a well-regularized from-scratch 4M-parameter CNN is within about 4–7 points of a large pretrained transformer on 10 s scene clips.

**MIL pooling comparison** ([arXiv 1810.09050](https://arxiv.org/pdf/1810.09050))
- Wang, Li, Metze compared max, mean, linear softmax (Σy_i² / Σy_i), exponential softmax and attention for weakly labelled sound event detection.
- Linear softmax was best. Max pooling gave too many false negatives (only one frame gets gradient); attention gave too many false positives ([same](https://arxiv.org/pdf/1810.09050); [secondary confirmation, arXiv 2006.01561](https://ar5iv.labs.arxiv.org/html/2006.01561)).

**PANNs CNN14 pooling** ([arXiv 1912.10211](https://arxiv.org/pdf/1912.10211))
- Global pooling after the last conv layer, using max and average operations, then a 2048-unit FC layer. Average-pooling downsampling inside the network outperformed max pooling; input is 64-bin log-mel ([same](https://arxiv.org/pdf/1912.10211)).
- CNN14 is about 80M parameters and its strong numbers rely on AudioSet (about 2M clips). Its pretrained weights are NOT allowed here.

**PCEN vs log-mel** ([Lostanlen et al., IEEE SPL 2019](https://archive.nyu.edu/bitstream/2451/60747/1/DCASE2019Workshop_Lostanlen_60.pdf); [NSF PAR](https://par.nsf.gov/servlets/purl/10313542))
- PCEN divides each mel band by a recursive (IIR-smoothed) estimate of its own energy, followed by root compression. It aims at robustness to channel distortion.
- It Gaussianizes magnitudes and decorrelates bands. It keeps transients and discards stationary noise and slow loudness changes; log-mel keeps the stationary background.

**Long-term statistics vs short-frame features**
- Saz et al.: per-second background occupancy features beat 10 ms PLP frames (72.4% vs 61.7%) with about 100× fewer frames and fewer Gaussians ([arXiv 1509.04934](https://arxiv.org/pdf/1509.04934)).
- Ekenel et al.: a simple 22-dimensional whole-video mean+std vector matched or beat a GMM over 1 s statistics (RAI 96% vs 86.6%; YouTube 70% vs 70.5%) ([PDF](https://cvhci.iar.kit.edu/395.php)).

### Inferences
- **Fix the TDNN's pooling first.**
  - The MIL-attention TDNN (0.49) is below the descriptor MLP (0.57). This matches the literature: long-term summary statistics are strong, and attention MIL is prone to false positives.
  - Try mean+std statistics pooling (x-vector style, i.e. the descriptor recipe learned end-to-end), or linear-softmax / mean+max pooling, in place of attention.
  - Aggregate over all crops of a clip at test time, averaging log-probabilities.
- **Keep the CNN/TDNN receptive field moderate** and depth/width small (≤5M parameters). Rely on pooling over many crops for long-range context rather than a huge receptive field.
- **PCEN and per-band mean** (inference): PCEN, or removing the per-band mean (CMN, cepstral mean normalization), strips recording-channel coloration. That helps cross-video generalization, but it can also remove genre-relevant production cues (studio EQ, music bed).
  - Option 1: feed both views (log-mel with the per-band mean kept, plus a normalized view) as two channels.
  - Option 2: use RFN, which interpolates between them (section 3).
- **Multi-resolution:** combine short crops (1–3 s, for event content such as laughter, music onsets, applause) with long crops (10–30 s, for turn-taking and rhythm). Pool clip-level statistics from both. This is a design inference; I found no direct ablation for genre.

### Gaps
- I found no from-scratch PANNs/CNN14 result on a dataset of about 3k clips.
- I found no quantitative PCEN-vs-log-mel ablation for broadcast or video genre.
- I found no direct study of short vs long crop length for genre classification. Kim et al. (ICASSP 2013) report 82% on 6 s segments vs 94% on whole shows (via [Saz et al.](https://arxiv.org/pdf/1509.04934)), which suggests that longer context helps.

## 3. Generalization to unseen source videos: what overfitting looks like and how to counter it

### Takeaway
Same-source leakage inflates accuracy dramatically.
- **Music genre:** artist/album filters drop accuracy from 71% to 27% in one collection.
- **Broadcast genre:** short-term PLP features score about 15–20 points higher on shows with a previous episode in training than on new shows.
- **Countermeasures** from DCASE device-generalization work (the closest analogue to "unseen channel/recording") give the largest from-scratch gains on unseen domains:
  - frequency-wise instance normalization (RFN; IFN = instance frequency-wise normalization; ResNorm);
  - Freq-MixStyle (FMS), which mixes per-frequency statistics between examples;
  - impulse-response (DIR) augmentation.
- **Factor analysis** (removing per-recording variability) gave about 29% relative error reduction in audio genre classification.

### Cited Findings
**Leakage evidence**
- Flexer and colleagues: the artist filter lowered one collection's genre accuracy from 71% to 27%. The album effect (shared production and mixing) is stronger than the artist effect even in 250k-song databases. Artist filters also shrink apparent differences between methods ([ISMIR 2007](https://archives.ismir.net/ismir2007/paper/000341.pdf); [CMJ 2010](https://muse.jhu.edu/article/393608)).
- Kim et al. (2006) attribute the album effect to frequency-domain features shared across an album's songs, i.e. production/mixing ([summary via search](https://archives.ismir.net/ismir2006/paper/000172.pdf)).
- Saz et al.:
  - PLP on shows with previous installments in training: 67.8%; on new shows: 52.6%.
  - Background-tracking features: 75.0% vs 68.4%.
  - Short-term spectral features "describe the phonemes or speakers" and are more sensitive to recurring speakers and environments ([arXiv 1509.04934](https://arxiv.org/pdf/1509.04934)).

**Normalization (RFN)** ([ar5iv 2206.12513](https://ar5iv.labs.arxiv.org/html/2206.12513))
- RFN(x) = λ·LayerNorm(x) + (1−λ)·IFN(x), where IFN normalizes each frequency bin per instance. It is inserted at the input and after every stage, with λ = 0.5.
- On BC-ResNet-8, DCASE2021 Task 1A (seen / unseen devices):
  - baseline 72.3 / 62.0;
  - IFN alone (λ=0) 72.6 / 69.4;
  - RFN 75.4 / 70.8 (overall 68.9 → 73.9);
  - plain instance norm did not help unseen devices (60.7).
- It won DCASE2021 Task 1A.
- In keyword spotting with 50 training speakers, RFN gave 76.6 vs 71.1 (λ=0) and 72.7 (λ=1). This is a speaker-generalization gain, directly relevant to unseen YouTubers ([same](https://ar5iv.labs.arxiv.org/html/2206.12513)).
- Related: Residual Normalization, a frequency-wise instance-norm with an identity shortcut ([arXiv 2111.06531](https://arxiv.org/pdf/2111.06531)).

**Augmentation (Morocutti et al.)** ([arXiv 2305.07499](https://arxiv.org/html/2305.07499v2))
- **Freq-MixStyle:** normalize each frequency band of a spectrogram, then re-scale with statistics mixed between two examples (Beta α = 0.4), applied to a fraction p = 0.4–0.8 of batches.
- **DIR augmentation:** convolve waveforms with random device impulse responses (66 public vintage-mic IRs, p = 0.4–0.6). Those IRs are external data — see the Inferences for a synthetic substitute.
- **CP-ResNet from scratch, TAU22 (1 s clips), unseen-device accuracy:**

| Method | Unseen-device accuracy (%) |
|---|---|
| Baseline | 48.3 |
| Mixup | 50.7 |
| DIR | 52.9 |
| FMS | 57.9 |
| DIR + FMS | 59.3 |

- **TAU20 (10 s clips), unseen-device accuracy:** 61.3 → 67.7 (FMS) → 68.7 (DIR+FMS).
- FMS cut the device-generalization spread (DG score) from 7.7 to 4.3. Gains were smaller for a <128K-parameter model and for the pretrained PaSST ([same](https://arxiv.org/html/2305.07499v2)).

**Session-variability removal**
- Factor analysis (subtracting U·x_session) moved PLP/GMM genre accuracy from 76% to 86% ([Rouvier 2009](https://www.isca-archive.org/interspeech_2009/rouvier09b_interspeech.pdf)).

**Adversarial invariance**
- Gradient-reversal speaker-adversarial training improved generalization to unseen speakers in speech emotion recognition. The same work warns that plain gradient reversal may not give truly invariant representations and adds an entropy-based speaker loss ([arXiv 1911.01533](https://arxiv.org/pdf/1911.01533)).
- Other domain-adversarial work exists ([arXiv 1903.09606](https://pdf.arxiv.org/pdf/1903.09606); [arXiv 1811.03055](https://arxiv.org/pdf/1811.03055)), but none tests very small datasets.

### Inferences
- **Validation must use GroupKFold by source video** (ideally by channel/uploader if that is inferable). Random clip-level splits will overstate the score badly, given the album-effect and repeated-show evidence above. Any comparison between models must use the same grouped folds.
- **Highest-value from-scratch additions for the TDNN/CNN:**
  - **(1) Freq-MixStyle** on the input spectrogram, p ≈ 0.5, α ≈ 0.4. It is parameter-free and needs no external data.
  - **(2) RFN** at the input and after each block, λ ≈ 0.5.
  - **(3) Synthetic channel augmentation in place of real device IRs** (to stay within "no external data"): random parametric EQ / random smooth spectral tilt per mel band, random short synthetic room IRs (exponentially decaying noise), codec-like band-limiting and dynamic-range compression.
  - **(4) Mixup across different videos.**
- **Descriptor MLP analogue of factor analysis / IFN:**
  - For per-clip descriptors, compute video-level means only from the clip itself. Never use cross-clip, same-video statistics at train time unless the same is possible at test time.
  - Consider adding "relative" descriptors, i.e. per-band deviations from the clip's own mean (instance normalization of descriptors), alongside raw ones.
  - LDA/WCCN-style projection that removes within-video variance is the i-vector-era counterpart of FA. It needs video IDs, which are available at train time.
- **Video-adversarial head:** gradient reversal predicting source-video ID (about 600 classes) is possible but risky with this little data. Within-class, cross-video contrastive or center-loss objectives are a gentler option (inference; untested in sources).

### Gaps
- I found no published from-scratch study of video/channel/uploader leakage specifically for YouTube category classification.
- I found no quantitative result for gradient-reversal invariance on datasets of about 3k items.

## 4. Multi-task use of language prediction as an auxiliary task or input for category

### Takeaway
I found no source studying spoken-language ID as an auxiliary task or input for audio genre/category classification. Evidence here is indirect only.

### Cited Findings
- Rouvier et al.'s corpus was single-language (French), so language could not confound genre there ([Rouvier 2009](https://www.isca-archive.org/interspeech_2009/rouvier09b_interspeech.pdf)).
- Multi-task vs adversarial use of an auxiliary speech attribute has been compared empirically for ASR. It shows that the same auxiliary label can be used either to share (multi-task) or to remove (gradient reversal) information ([arXiv 1812.03483](https://arxiv.org/pdf/1812.03483)).

### Inferences
- **Language as input or auxiliary target:** if language labels exist and correlate with category in train and test (e.g. some categories dominated by certain languages), use language as (a) an input one-hot/probability to the category head or (b) an auxiliary target, sharing the encoder.
- **If the correlation is spurious** (language marks a specific uploader), it can worsen unseen-video generalization. In that case, condition on language rather than predicting it, and check the gain on grouped-by-video folds.
- **Check before relying on it:** look at the category × language contingency table and the per-language macro-F1 on grouped folds.

### Gaps
- I found no academic source with numbers on language-ID-as-auxiliary for genre/topic classification, and I did not run a targeted search for multilingual genre-classification papers.
