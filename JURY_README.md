# Jury notes for team bsbsnaw

| Challenge                                             | Best recorded public score | Better score |
| ----------------------------------------------------- | -------------------------: | ------------ |
| [02 – Plankton](challenge-02-plankton/comparisons.md)         |                **0.58129** | Higher       |
| [04 – Noisy Tongues](challenge-04-noisy-tongues/comparisons.md)    |                **0.64105** | Higher       |
| [OCR – Tifinagh text](challenge-ocr-tifinagh/SUBMISSIONS.md) |                **0.37043** | Lower        |

We trained all submitted models from scratch using only the competition training data. Each model makes a prediction for one image or audio clip at a time.

## Challenge 02 – Plankton

- **Goal** — Identify one of 14 known types of plankton or mark the image as **unknown**.
- **Main problem** — Four types had only 90 examples each. Rejecting too many rare examples hurt our score, which multiplies the known types’ average F1 by F1 for unknowns.
- **What we did** — We trained a small ResNet on 4,800 full images. We checked how closely each image matched a known type and how uncertain the model was. We set the cutoff using training images only.
- **How we tested it** — We left out two types at a time and treated them as unknown. Adjusting for how much each type varies helped on four of seven pairs but scored only **0.55939** on Kaggle.
- **Result** — A second run of the original recipe with a different random seed raised our best public score from **0.57712 to 0.58129**.

## Challenge 04 – Noisy Tongues

- **Goal** — Identify the language and video topic from a noisy audio clip.
- **Main problem** — Each language counted equally, but we had only 9 Spanish clips and 5 Zulu clips.
- **What we did** — We combined several audio models. Our checks showed they often missed Spanish, so we gave Spanish more weight in close calls.
- **Result** — That change alone raised our public score from **0.59054 to 0.64105**.

## OCR – Reading Tifinagh text

- **Goal** — Turn an image of printed Amazigh text into typed text.
- **Main problem** — Many test images had faint letters or several lines of text.
- **What we did** — We trained on faded and stacked copies of the original images. We also straightened the text and separated the lines so the model could read them in order.
- **Result** — Better line detection and extra training on faint text cut our public error score from **0.41609 to 0.37043**.
