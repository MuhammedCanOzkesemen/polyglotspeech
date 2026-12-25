# PolyglotSpeech

Speech recognition for **Polish**, **English** and **Turkish**.

PolyglotSpeech finds the speech in a recording, transcribes it with Whisper and warns when the
text looks wrong. Every result is measured on held-out data. Language analysis (named entities,
word classes, keywords) is planned for after the first complete version.

> **Status:** work in progress (day 5). Sections marked *pending* are filled in only
> when the corresponding result has actually been measured.

## Results

### Validation (used for model selection)

FLEURS validation split, Whisper-small baseline, greedy decoding, measured on a Kaggle
Tesla T4 with code commit `36d3039`. Raw results:
[results/baseline-validation-36d303948781](results/baseline-validation-36d303948781).

| Language | Model | Utterances | Audio | WER | CER |
|---|---|---|---|---|---|
| Polish | Whisper-small (baseline) | 338 | 0.84 h | 17.27% | 5.36% |
| English | Whisper-small (baseline) | 394 | 1.05 h | 7.00% | 3.10% |
| Turkish | Whisper-small (baseline) | 338 | 1.12 h | 16.06% | 4.31% |

WER and CER are corpus-level (total errors / total reference length) after the project's
normaliser (version 2); digits and number words are not unified, so "4" and "four" count
as different words. One English and one Turkish recording are longer than 30 s and were
decoded whole with Whisper's sequential long-form algorithm.

### Which model? (experiment B)

Pretrained Whisper models on validation and development data, one session on one T4. WER in %:

| Model | Polish FLEURS | Polish MLS | Polish + babble | English | Turkish | Latency | Memory |
|---|---|---|---|---|---|---|---|
| **large-v3** | **5.12** | **5.08** | 30.02 | **4.79** | **7.30** | 1.32 s | 3.37 GB |
| **large-v3-turbo** | 5.51 | 5.67 | 30.42 | 5.30 | 7.64 | 0.40 s | 1.69 GB |
| medium | 8.66 | 9.04 | 37.26 | 5.81 | 10.40 | 0.95 s | 1.71 GB |
| small | 17.27 | 14.65 | 80.24 | 7.00 | 16.06 | 0.51 s | 0.58 GB |

Latency is the median for one Polish utterance; babble is six competing talkers at 5 dB. Both models in bold go on;
large-v3 leads by a small margin, turbo is about three times as fast in Polish. **Without speech, both invent text**, so
neither is used without protection yet. Intervals and limits:
[docs/model-comparison-plan.md](docs/model-comparison-plan.md#8-result), plan against invented text:
[docs/hallucination-plan.md](docs/hallucination-plan.md).

### Which engine, and which model for Turkish? (experiment C3)

Complete system on one T4, one user, from the recording to the checked text. Median in seconds:

| System | Polish | English | Turkish | Confidence |
|---|---|---|---|---|
| transformers (Cohere, large-v3) | 0.96 | 0.76 | 1.47 | yes |
| transcribe.cpp (Cohere, large-v3) | **0.18** | **0.17** | 0.93 | no |
| Cohere in transformers, large-v3 in CTranslate2 | 0.93 | 0.74 | **0.84** | yes |

All engines keep the accuracy of the models. In Turkish, Bitig makes fewer errors than large-v3: 5.90% against 7.29% WER on FLEURS and
14.69% against 17.75% on media recordings. Nothing is final: this is clean speech, and a wrongly selected language or a missing sentence is
rarely noticed. Result and open risks: [docs/engine-comparison.md](docs/engine-comparison.md).

### What happens outside the studio? (experiment C1)

Noise, rooms, a table microphone and accents, on validation data. **No system is proposed yet**, because the voice detection removes
quiet speech: it costs 2.6 points of WER in difficult English. Cohere (Polish, English) and Bitig (Turkish) stay ahead of large-v3 in all
six main comparisons. A distant microphone doubles the errors of Cohere, from 10.4% to 22.0%.

- Result: [docs/robustness-result.md](docs/robustness-result.md)
- Cause of the lost speech, and the solution that C1b confirmed (*gate*: the detector only decides whether somebody speaks): [docs/voice-detection.md](docs/voice-detection.md)
- Test with real microphones, prepared: [docs/microphone-test.md](docs/microphone-test.md)

### Test (final evaluation only)

| Language | Model | WER | CER |
|---|---|---|---|
| Polish | Whisper-small (baseline) | *pending* | *pending* |
| Polish | Whisper-small + LoRA | *pending* | *pending* |
| English | Whisper-small (baseline) | *pending* | *pending* |
| Turkish | Whisper-small (baseline) | *pending* | *pending* |

The FLEURS test split is evaluated once, at the end. Methodology: see
[ARCHITECTURE.md](ARCHITECTURE.md#6-evaluation-methodology).

### Fine-tuning run E1 (Polish, selection result)

LoRA on the FLEURS training split (2,841 utterances, 5 epochs, 63 minutes on one T4). Validation
WER inside the training pipeline, on the same 338 utterances:

| Model | Word errors | WER | CER |
|---|---|---|---|
| Whisper-small before training (step 0) | 1,024 of 5,936 | 17.25% | 5.36% |
| Best checkpoint (step 300) | 956 of 5,936 | 16.11% | 4.82% |

The validation split also chose the checkpoint, so its WER is optimistic. Raw results:
[results/e1-lora-pl-be8069939ee0](results/e1-lora-pl-be8069939ee0).

### Does E1 beat the base model? No

Both models evaluated in one session, compared with a paired cluster bootstrap:

| Data | Base WER | E1 WER | Difference (95% CI), points | Conclusion |
|---|---|---|---|---|
| FLEURS validation | 17.27% | 16.16% | -1.11 (-2.30 to +0.05) | inconclusive |
| MLS audiobooks (out of domain, 4 speakers) | 14.65% | 17.25% | +2.61 (+1.77 to +3.52) | **worse** |

The gain on FLEURS is not demonstrated, and the model got worse on other speech, most likely by
overfitting to 1,446 training sentences. The base model stays in use. Analysis and next step:
[docs/evaluation-results.md](docs/evaluation-results.md).

A follow-up without training applied only part of E1's weight change. At 25% strength the gain on
FLEURS is demonstrated (-1.21 points, -1.79 to -0.66) and MLS does not get worse (-0.20, -0.61 to +0.20).
This was measured on development data and is not adopted; it shows that E1 moved too far from the base
model: [docs/e1-diagnosis-plan.md](docs/e1-diagnosis-plan.md#6-result).

## The product: speak and read

```bash
polyglotspeech serve --route tr=bitig-large-v1@ctranslate2 --route pl=cohere-transcribe-2 --route en=cohere-transcribe-2
```

This opens a page on `http://127.0.0.1:8000/`: choose a language, press the button, speak, and correct the text. It needs the optional `asr` extra,
[requirements/engines.txt](requirements/engines.txt) for Turkish, and a GPU to be fast. On Linux, `bash scripts/trial.sh pl en` installs
and starts it; [docs/voice-trial.md](docs/voice-trial.md) has test sentences and the waiting time without a GPU.

- **Nothing is stored.** Recordings stay in memory, and neither audio nor text reaches a log.
- **It warns** about very short answers, missing or invented words and uncertain texts, and says so when it heard no speech.
- **It shows no confidence value.** On clean speech, 293 of 297 texts with exactly one wrong word had a confidence of at least 0.90. The page therefore
  always asks for a look at the text and plays the recording again.
- There is no login. It listens only on the computer it runs on; a public address needs TLS and access control in front of it.

CI uses it like a person: a real Chrome, a microphone that plays a public recording, and the real models ([tools/check-app.mjs](tools/check-app.mjs)).

## Live demo

*Pending (day 8).*

## Quick start

Requirements: Python 3.12 or 3.13 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run python -m polyglotspeech data info --lang pl --split validation --decode 50
```

Example output (measured on day 1):

```
FLEURS pl_pl / validation (revision 70bb2e84b976)
  utterances : 338
  total      : 0.84 h
  mean       : 9.00 s
  min / max  : 3.84 s / 22.62 s
  decoded    : 50 utterances, 458.2 s, all 16 kHz mono
```

## Transcribe a recording

```bash
polyglotspeech transcribe recording.wav --lang tr
```

This needs the optional `asr` extra and, for the default model (large-v3), a GPU. It reads WAV, FLAC,
Ogg or MP3 up to 60 seconds. Silero VAD removes everything that is not speech, so silence never
reaches the model. Text that repeats itself or has too few or too many words for the length of the speech gets a
warning; it is never changed. `--json` adds the time of every stage. The recording stays in memory, and
neither audio nor text is stored or logged. The code is in `src/polyglotspeech/pipeline`; how well the
protection works on difficult audio is [not measured yet](docs/robustness-plan.md).

## Evaluation

Model inference needs the optional `asr` extra (PyTorch and transformers) and is run on a GPU
notebook rather than locally: [notebooks/baseline_eval.ipynb](notebooks/baseline_eval.ipynb)
(Kaggle, with Colab as fallback) installs a pinned commit and calls the CLI:

```bash
polyglotspeech eval --lang pl --split validation --output-dir results/baseline/pl
```

Each run writes `summary.json` (configuration, versions, GPU, corpus WER/CER) and
`utterances.jsonl` (per-utterance texts and error counts). The test split is refused unless
`--final-test` is given; model selection uses the validation split only.

`--model medium`, `large-v3` or `large-v3-turbo` selects a larger model, `--babble-snr 5` adds
competing talkers, and `polyglotspeech nonspeech` counts text invented for silence and noise.
[notebooks/model_comparison.ipynb](notebooks/model_comparison.ipynb) compares the candidates for
the base model with these tools ([result](#which-model-experiment-b)).

`--model cohere-transcribe-2` selects Cohere Transcribe 2, which supports Polish and English but not
Turkish. [notebooks/cohere_comparison.ipynb](notebooks/cohere_comparison.ipynb) compares it with the
Whisper finalists ([result](docs/cohere-comparison-plan.md#8-result): 2.76% against 5.12% WER in Polish). `--precision fp32` checks
whether FP16 changes a result. `polyglotspeech memory --route pl=cohere-transcribe-2 --route tr=large-v3`
measures a system of several models with all of them loaded.

`--condition noise-5 room` adds recorded noise or the sound of a real room, `--dataset ami-table` or `edacc` evaluates English conversations,
and `--voice-detection` gives the model only the detected speech. `polyglotspeech judge` applies the decision rule to the results.
[notebooks/robustness.ipynb](notebooks/robustness.ipynb) runs the whole test.

## Training

Polish LoRA fine-tuning needs the optional `train` extra (adds peft and accelerate) and runs
on a Kaggle T4 notebook that installs a pinned commit and calls the CLI:

```bash
polyglotspeech train --config configs/e1_lora_pl.toml --output-dir runs/e1
```

The configuration file pins the base model, dataset revision, seed, LoRA, SpecAugment and
optimiser settings. Checkpoints go to a private Hugging Face repository after every
evaluation, and a new session resumes from the latest one. Validation WER, computed with the
same normaliser and metrics as `polyglotspeech eval`, drives early stopping and checkpoint
selection; the test split is never read during training. Plan, hyperparameter rationale and
risks: [docs/training-plan.md](docs/training-plan.md).

Before the real run, [notebooks/train_smoke.ipynb](notebooks/train_smoke.ipynb) trains 20
steps, stops, resumes in a new process and checks the mechanics. Smoke run 3 passed all 10
gates (peak GPU memory 5.48 GB of 15 GB; step-0 WER equal to the baseline on the same rows):
[results/smoke-lora-pl-56b0ed820704](results/smoke-lora-pl-56b0ed820704). The first two runs
found an out-of-memory error and three bugs, all fixed and documented in the plan.
[notebooks/train_e1.ipynb](notebooks/train_e1.ipynb) runs E1. An adapter is published only
if its validation WER beats the untrained model's; otherwise the run record says that the base
model stays best. In E1 the best checkpoint did beat it on
validation, but the later comparison did not confirm an improvement (see
[Results](#fine-tuning-run-e1-polish-selection-result)).

## Development

```bash
uv sync                          # install locked dependencies (add --extra asr for models)
uv run ruff check .              # lint
uv run ruff format --check .     # formatting
uv run python -m mypy            # type check (strict)
uv run pytest                    # tests (>= 80% coverage)
uv run pip-audit                 # dependency vulnerability scan
uv run python -m pre_commit install   # run ruff before every commit
```

`requirements/notebook-constraints.txt` is generated from `uv.lock` for the GPU notebooks;
CI fails when it is stale. After a dependency update, including a Dependabot pull request
that changes `uv.lock`, regenerate and commit it:

```bash
bash scripts/export-notebook-constraints.sh
```

The pre-commit hooks call `uv`, so `uv` must be on `PATH`. On Windows, if uv was installed
with `pip install --user uv`, add `%APPDATA%\Python\Python312\Scripts` to the user `PATH`.

**On the maintainer's Windows machine none of these commands is run.** Smart App Control blocks unsigned
native libraries that mypy, pytest and pip-audit load, so all checks run in GitHub Actions on every
pull request, and the pre-commit hook is switched off there. See the rule in [AGENTS.md](AGENTS.md). Only
the secret scan runs locally before a push; it needs git and grep, no Python:

```bash
bash scripts/check-secrets.sh
```

Tools are started with `python -m` where possible. On Windows machines with Smart App
Control, freshly generated `.exe` launchers in `.venv\Scripts` (such as `mypy.exe`) can be
blocked, while `python -m <tool>` runs the same code.

## Project documents

- [ARCHITECTURE.md](ARCHITECTURE.md) — design, data flow, evaluation and security decisions
- [docs/quality-roadmap.md](docs/quality-roadmap.md) — proposed targets, models and experiments
- [docs/model-comparison-plan.md](docs/model-comparison-plan.md) — how the base model is chosen
- [docs/engine-comparison.md](docs/engine-comparison.md) — engines, waiting time and the Turkish model
- [docs/robustness-plan.md](docs/robustness-plan.md) — tests in difficult conditions and their rules
- [docs/voice-detection.md](docs/voice-detection.md) — why speech was lost, and how the solution is confirmed
- [docs/short-answers.md](docs/short-answers.md) — why short answers disappeared, and the rule that keeps them
- [docs/silence.md](docs/silence.md) — why silence or typing became words, and the rule against it
- [docs/turkish-latency.md](docs/turkish-latency.md) — why Turkish is slow without a GPU, and what would make it fast
- [docs/turkish-hybrid.md](docs/turkish-hybrid.md) — an optional Turkish route with less invented text, measured on independent recordings
- [docs/e1-diagnosis-plan.md](docs/e1-diagnosis-plan.md) — diagnosis of E1 without training
- [docs/e3-data-review.md](docs/e3-data-review.md) — quality, licence and speakers of VoxPopuli
- [AGENTS.md](AGENTS.md) — rules for AI-assisted development in this repository

## Data and licences

- [FLEURS](https://huggingface.co/datasets/google/fleurs) — Conneau et al., 2022, licensed
  under CC-BY-4.0. Revision pinned in `src/polyglotspeech/data/fleurs.py`.
- [Whisper](https://github.com/openai/whisper) — code MIT; the
  [whisper-small weights](https://huggingface.co/openai/whisper-small) used here are Apache-2.0.
- [MediaSpeech](https://www.openslr.org/108/) — Kolobov et al., 2021, licensed under CC-BY-4.0. A part of the Turkish
  recordings checks Turkish outside FLEURS. Revision pinned in `src/polyglotspeech/data/mediaspeech.py`.
- [AMI](https://huggingface.co/datasets/edinburghcstr/ami) (CC-BY-4.0) and [EdAcc](https://huggingface.co/datasets/edinburghcstr/edacc)
  (CC-BY-SA-4.0) — English meetings and accents. Revisions pinned in `src/polyglotspeech/data/conversations.py`.
- [RIRS_NOISES](https://www.openslr.org/28/) — Ko et al., 2017, Apache-2.0. Recorded noises and rooms, pinned in
  `src/polyglotspeech/data/acoustics.py`.
- [Cohere Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) and
  [Bitig Large 1.0](https://huggingface.co/turkish-sa-asr/bitig-large-v1.0) — Apache-2.0. Compared, not yet chosen.
- [Silero VAD](https://github.com/snakers4/silero-vad) — code and model MIT. Our network definition is adapted from it: see
  [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- This project is licensed under the MIT licence. See [LICENSE](LICENSE).
