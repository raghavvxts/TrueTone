# TrueTone handoff

This file is the starting point for the next developer or AI agent. Read it before changing code, models, documents, or the app.

## Current project state

- Repository: `https://github.com/raghavvxts/TrueTone`
- Project: **TrueTone** — multimodal sarcasm detection from target text and speech.
- Project ID: **PID-02**. This is not a team ID; no separate team ID was found in the committed PPT versions.
- Institution: Bennett University, Greater Noida, India.
- Instructor: Dr. Saurabh Kumar Srivastava.
- Current reference commit when this handoff was written: `8dc4b66efa833e8d7ed28b85c671a68a17df890d`.

| Member | Enrolment |
|---|---|
| Manas Sharma | S24CSEU2420 |
| Raghav Vats | S24CSEU1665 |
| Vaibhav Singh | S24CSEU1668 |
| Sumit Bhati | S24CSEU2870 |

## What is final

- Main discussion file: [`../TrueTone.ipynb`](../TrueTone.ipynb). Its default `RETRAIN = False` mode reviews the committed implementation and results. Set it to `True` only to download data and rerun the full pipeline.
- Final trained serving bundle: [`../models/truetone_lr.joblib`](../models/truetone_lr.joblib), with provenance in [`../models/manifest.json`](../models/manifest.json).
- Final dataset: **MUStARD++**, 1,202 target utterances, balanced at 601 sarcastic and 601 non-sarcastic.
- Baseline retained for comparison only: MUStARD, 690 utterances, under [`../models/baseline/`](../models/baseline/) and [`../research/baseline/`](../research/baseline/).
- Final presentation: [`../presentations/TrueTone-PID-02.pptx`](../presentations/TrueTone-PID-02.pptx).
- Final paper: [`../paper/TrueTone_IEEE_Paper.pdf`](../paper/TrueTone_IEEE_Paper.pdf). Keep `paper/` PDF-only.

Do not rename archived MUStARD artifacts as MUStARD++. Do not claim that the baseline and final weights are the same model.

## Actual model

The final classifier is class-balanced logistic regression with a 0.5 threshold. It concatenates frozen features:

| Block | Dimensions |
|---|---:|
| RoBERTa-large target-text embedding | 1,024 |
| CardiffNLP text sentiment | 3 |
| WavLM-large audio embedding | 2,048 |
| Acoustic/prosodic statistics | 58 |
| Frozen SUPERB speech-emotion probabilities | 4 |
| Text–voice valence mismatch | 6 |
| Total | 3,143 |

Each feature block is standardized, clipped to `[-5, 5]`, then divided by the square root of its dimension before concatenation. Three-fold tuning selects `C` from `[0.1, 0.5, 2, 10, 50, 300, 1000]` by log loss. Encoders are frozen: no encoder fine-tuning and no final gated network.

The app has two sarcasm modes in the final bundle: **Text + speech** and **Speech reference**. Speech reference still contains transcript-derived speaking-rate features, so it is not strictly text-free.

## Genuine measured results

The comparable experiment uses 688 shared MUStARD/MUStARD++ targets, repeated stratified grouped five-fold validation, three seeds (42, 43 and 44), with each clip's three out-of-fold probabilities averaged.

| Text + speech | MUStARD baseline | Final MUStARD++ |
|---|---:|---:|
| Sarcastic-class F1 | 0.744 | 0.761 |
| Accuracy | 0.741 | 0.751 |

MUStARD++'s observed F1 increase is `+0.017`; its paired 95% group-bootstrap interval is `[-0.007, +0.042]`. It includes zero. The project selects MUStARD++ because it is the required final dataset and performs favorably here, but it must not claim conclusive universal superiority or live-microphone accuracy.

Full evidence: [`../results/mustardpp/report.md`](../results/mustardpp/report.md), CSVs in [`../results/mustardpp/`](../results/mustardpp/), and the paper.

## Known limitations and honest claims

- Evaluation uses scripted-TV clips. It does not establish accuracy for live microphones, unseen speakers, or all accents/languages.
- The final serving refit is trained on all 1,202 targets. Its training predictions are not an evaluation score.
- Grouping exact duplicate target utterances cannot remove every related dialogue, episode or speaker effect.
- Inner C selection reuses outer-train scaling; preprocessing is not fully nested inside inner folds.
- Automatic Whisper transcription can mishear speech. The user should review or manually correct a transcript in the app.
- The default four-class delivery estimate supports only neutral, happy, angry and sad. It is uncalibrated and is not a verified statement about a person's feelings.
- [`../models/truetone_emotion.joblib`](../models/truetone_emotion.joblib) is an optional nine-class MUStARD++ surface-emotion candidate. It is experimental, not default, and it does not alter sarcasm predictions. Its pooled leave-one-show-out macro F1 is weak; do not promote it as an improvement.
- The optional conflicting-cues indicator is a separate polarity heuristic. It does not modify the sarcasm score.
- Demo clips and generated-audio checks are showcase/stability checks, not independent accuracy evidence.

## Repository map

| Location | Purpose |
|---|---|
| `TrueTone.ipynb` | Primary professor-facing notebook |
| `experiment/` | Dataset download, preparation, grouped evaluation and optional microphone protocol |
| `inference.py` | Audio validation, ASR, frozen feature extraction and prediction |
| `app.py`, `ui/` | Local Gradio app and theme |
| `desktop/`, `scripts/build_desktop_app.py` | macOS launcher that owns the local server lifecycle |
| `models/` | Final, baseline and optional emotion artifacts |
| `results/mustardpp/` | Final MUStARD++/MUStARD comparison evidence |
| `results/emotion/` | Experimental emotion-head evidence |
| `results/app-audit/` | App checks, limitations and improvement plan |
| `scripts/` | Document, app, demo and verification utilities |
| `tests/` | Automated checks |
| `data/`, `truetone/`, `.venv/` | Ignored local datasets, caches, recordings and environment |

## Run and verify

Use Python 3.12. From the repository root:

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-ui.txt
.venv/bin/python -m unittest discover -s tests -v
node --test tests/test_theme.cjs
```

Run the browser app:

```sh
.venv/bin/python app.py
```

Open `http://127.0.0.1:7860`. It is localhost-only. First use downloads frozen encoder checkpoints and Whisper Tiny English; they occupy several GB and later launches reuse the cache. Audio is processed locally after the downloads. The app accepts 1–30 seconds of English speech.

For macOS, [`TrueTone.app`](../desktop/) is built separately and starts a server on port 7861 only while the app window is open. Rebuild it after moving this repository:

```sh
.venv/bin/python scripts/build_desktop_app.py /Applications/TrueTone.app
```

Use the built-in MacBook microphone with the lid open, or choose an external microphone. Personal recordings must remain untracked.

## Reproduce data preparation and training

These commands require network access, disk space for videos/features/checkpoints, and substantial time:

```sh
.venv/bin/python experiment/download.py
.venv/bin/python experiment/prepare_baseline.py
.venv/bin/python experiment/prepare.py
.venv/bin/python experiment/compare.py
```

`compare.py` writes the paired comparison and refits the final MUStARD++ bundle on all 1,202 prepared targets. To refit only from existing prepared MUStARD++ features:

```sh
.venv/bin/python scripts/prepare_live_model.py
```

After a feature-function, label, or artifact change, regenerate features, rerun evaluation, refit, update the manifest, run tests, rebuild paper/PPT if results changed, and inspect those documents visually. Never change a feature function without regenerating compatible weights.

## Documents and demos

```sh
.venv/bin/python scripts/build_paper.py
.venv/bin/python scripts/update_presentation.py
.venv/bin/python scripts/prepare_demos.py
```

`prepare_demos.py` requires the locally prepared data. Its clips are training-seen examples for presentation playback only. Do not commit them as personal recordings or describe them as independent tests.

## Accounts, platforms and secrets

- GitHub repository owner/account: `raghavvxts`; remote is `https://github.com/raghavvxts/TrueTone.git`.
- GitHub is the only account required to push this repository. Use the authenticated GitHub CLI/token/key already configured on the current machine, or authenticate with the repository owner's account. Do not commit tokens, passwords, personal email addresses, session cookies, or `.env` files.
- Dataset/model sources: the official MUStARD++ GitHub annotations, the MUStARD GitHub baseline, and Hugging Face's `sifan077/MUStARD_plus_plus` mirror. Public downloads do not require a project-specific hosted account in the committed setup.
- No Vercel deployment is part of the final project. The app is local-only and should not claim a public web URL.
- The exact email tied to a local Git identity is machine-specific and intentionally omitted from this public file. Inspect it locally with `git config user.email` if needed; never add it here unless every team member agrees it should be public.

## Safe maintenance rules

1. Start with `git status`, read this file and `README.md`, then inspect the relevant evidence before changing anything.
2. Keep the repository name **TrueTone**. Do not reintroduce the old Sarcastone name.
3. Preserve the MUStARD baseline as a comparison. The final app and paperwork should identify MUStARD++ accurately.
4. Keep personal recordings, datasets, caches, virtual environments, tokens and generated temporary audio out of Git. Check `.gitignore` and `git status` before every commit.
5. Do not overstate results: report F1 separately from accuracy and retain the confidence-interval caveat.
6. Before commit: run relevant tests, `git diff --check`, inspect changed paper/PPT visually, then commit and push to `origin/main` only when the change is ready.

## First actions for a future agent

1. Clone the repository and read this file, `README.md`, and `docs/PROJECT_GUIDE.md`.
2. Run the test commands above before edits.
3. If only explaining the project to the professor, use `TrueTone.ipynb` in review mode; do not download/retrain during the demonstration.
4. If improving live-speaker performance, follow [`microphone-study.md`](microphone-study.md): collect consented, human-labelled recordings with speaker-separated train/calibration/test splits. Do not use private examples as unlabelled training data or claim improvement without an independent test set.
