# Lab 06: Speech technology and text-to-speech

**BME MSc Deep Learning / VITMMA19 · Fall semester 2026/2027**  
**Instructor:** Dr. Mohammed Salah Al-Radhi

[Back to the course overview](../README.md)

Lab 6 connects the speech technology lecture with the three stages of a text-to-speech (TTS) system in PyTorch: **text → acoustic features → waveform**. We first work through text normalisation and grapheme-to-phoneme conversion, the source–filter model, harmonics and formants, mel-cepstra, the alignment problem, the length regulator, and causal dilated convolutions together. You then build and debug a small TTS system for a toy language and find out where its voice comes from: which parts of the speech an acoustic model recovers from text, which it needs from pitch, and whether a standard objective metric agrees with your ears.

The training engine is supplied, and each run takes about 10–15 seconds on a CPU. The main work is computing small examples by hand, predicting results before running, planning code before writing it, debugging, and explaining what you observe with validation evidence. This is the last and most demanding lab of the semester: it includes hand-checked implementations, an audit of a teammate's "causal" vocoder, a blind listening test and a claim about evaluation metrics.

## Materials

| Material | Notebook | Run in Google Colab |
| --- | --- | --- |
| Follow with the instructor | [Guided notebook](01_BME_DL_Lab6_Guided.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/malradhi/bme-dl-labs-2026-2027-fall/blob/main/lab_06/01_BME_DL_Lab6_Guided.ipynb) |
| Complete independently and submit | [Assignment notebook](02_BME_DL_Lab6_Assignment.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/malradhi/bme-dl-labs-2026-2027-fall/blob/main/lab_06/02_BME_DL_Lab6_Assignment.ipynb) |

## Learning objectives

- Describe speech with the source–filter model: F0 and harmonics (the source), formants (the filter), voicing, and coarticulation.
- Estimate F0 and voicing from a waveform with the autocorrelation, and choose a voicing threshold for noisy speech on validation data.
- Explain the time–frequency trade-off of the spectrogram and what it means for an acoustic model.
- Implement mel-cepstral distortion (MCD) and dynamic time warping (DTW), and explain what each forgives and hides.
- Extract phone durations from attention, diagnose skipped and repeated phones, and explain why FastPitch-style models predict durations explicitly.
- Implement the length regulator of a duration-based acoustic model, and separate what context, phones and pitch each contribute.
- Prove whether a convolution is causal, compute receptive fields of dilated stacks, and compare teacher-forced loss with free-running generation in a WaveNet vocoder.
- Use the source–filter idea inside a neural acoustic model, and evaluate TTS with objective metrics and a small blind listening test.
- Test a claim experimentally, including suggestions from AI tools, and freeze a decision before a single test evaluation.

## Session structure

**30 minutes guided work + 60 minutes independent work, including submission.**

| Assignment task | Minutes | Points |
| --- | ---: | ---: |
| T1 · Pitch from a waveform | 8 | 3 |
| T2 · Comparing sequences: MCD, DTW and attention | 12 | 4 |
| T3 · The acoustic model: context and pitch | 14 | 5 |
| T4 · A neural vocoder that must not see the future | 12 | 4 |
| T5 · Put the source back, evaluate honestly, test once | 10 | 4 |
| Check and submit | 4 | — |
| **Assignment total** | **60** | **20** |

Each task has parts a, b and c. Optional deeper investigations follow T5 for students who want to go further. They are not part of the 20 points.

## Before you start

1. Open the notebook in Colab and select **File → Save a copy in Drive**.
2. Use a Python 3 runtime. **A CPU runtime is sufficient; a GPU is optional.** No paid compute, account, or API key is required.
3. Run the setup cells first. No download is needed: all speech is generated in the notebook. Keep Colab's existing PyTorch, NumPy, SciPy and pandas packages.
4. Headphones help in T5b but are not required; you can judge from spectrograms instead and say so.
5. Work in order. Supplied helper cells can be expanded for inspection; the assignment contains deliberate TODOs that stop the notebook until you complete them.

The data are a **toy language** with eleven phones (silence, five vowels `a e i o u`, voiced consonants `m n l`, voiceless fricatives `s f`), produced by a **source–filter synthesiser** at **8 kHz**. Each utterance is a random sentence of 3–4 words, about 2 seconds long, with its own speaker (mean pitch 90–230 Hz and vocal-tract length), a falling pitch contour with occasional accents, and smooth formant transitions between phones. For every utterance you have the text, the phone sequence with durations in 10 ms frames, the waveform, the log spectrogram (129 bins, 0–4 kHz), and the true F0 and voicing of every frame: **480 training, 120 validation and 120 test utterances**.

- **Validation** also contains a *phone-line* copy of every waveform, with noise at 10 dB SNR, used for the pitch tracker in T1.
- **Test** utterances are built only when you open them, once, at the end of the assignment. The guided notebook never evaluates test data.

The toy language and its synthesiser are an artificial classroom problem, not recordings of real speech and not a benchmark. Objective scores such as MCD are therefore larger than published values for real TTS systems and should be compared only between runs in this lab.

## Experiment rules

Every acoustic-model run uses the same fixed settings: **15 epochs, batch size 16, Adam with a one-cycle learning-rate schedule (peak 2e-3), seed 42, and a masked mean-squared error on the normalised log spectrogram**. Durations and F0 come from the data (teacher forcing, as in FastPitch training). Vocoder runs use **300 steps on 512-sample windows**. The engine keeps the final model, so differences come from the model, not from when training stopped.

Before each task's training runs, record numerical **predictions** with `predict(...)`; the engine refuses to train until you have. Several TODOs start with a **hand calculation** that your code is then checked against, or a short written **plan** (shapes, a formula, or what a test must show). Predictions and plans are marked for being specific and reasoned, not for being right.

You change only what each task allows: the length regulator in T3, the convolution layer in T4, the harmonic part of the output head in T5a, and at most one extra acoustic run in T5b. Every run is recorded in the experiment log. A name cannot be reused for different settings, so unsuccessful runs remain visible as evidence.

The objective metrics are the **log-spectral distance (LSD)**, the **mel-cepstral distortion (MCD)**, and, after resynthesising speech from the predicted spectrogram, the **voicing error** and **F0 RMSE**. **Select the final acoustic model by validation LSD.** Marks reward valid experiments, evidence, and interpretation, not a particular score. An unsuccessful experiment that is well explained can receive full credit.

The final test evaluates the run selected by the stated validation rule. Write your decision first, then open the test set once. Do not change the model after seeing test results.

## AI assistance

You may use AI tools such as ChatGPT or Claude. Declare what you used and how you checked it at the top of the notebook. Hand-computed values, predictions and listening ratings must be your own and are recorded before the results that would reveal them. In T5b, AI users test one suggestion from their assistant experimentally; students who did not use AI test a supplied claim instead. Both paths are assessed on the quality of the test and the conclusion, not on whether the claim turns out to be true.

## Submission

Submit **one executed notebook** named **`YOUR_NEPTUN_DL_Lab06.ipynb`** to Moodle **before the lab ends**. Include your name, Neptun code, assistance declaration, completed code, hand values, written plans and predictions, listening ratings, all required tables and pictures, and your final decision. Keep outputs when saving. A Colab sharing link alone is insufficient.

If you restart and rerun, reproduce the same frozen plan, predictions and ratings; do not change them in response to results. Submit partial work on time if necessary and explain what remains incomplete. If you do not yet have Moodle access, keep a downloaded copy, inform the instructor before the deadline, and email the work as stated in the main course README.

Work on your own submission, follow the course rules for collaboration and AI assistance, and be ready to explain your results. Keep completed answers and personal student details out of the public repository. Dataset and framework credits are provided in both notebooks.
