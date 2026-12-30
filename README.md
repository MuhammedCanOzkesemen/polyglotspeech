<h1 align="center">PolyglotSpeech</h1>

<p align="center">Speech recognition for <b>Polish, English and Turkish</b> in the browser</p>

<p align="center">
  <a href="https://muhammedozkesemen-polyglotspeech.hf.space"><b>Live demo</b></a> &nbsp;·&nbsp;
  <a href="https://github.com/user-attachments/assets/c2258c93-4f4e-4873-91e0-d5c89a9f13e8"><b>Video, 60 seconds</b></a> &nbsp;·&nbsp;
  <a href="#results"><b>Results</b></a> &nbsp;·&nbsp;
  <a href="ARCHITECTURE.md"><b>Architecture</b></a>
</p>

<!-- The cover shares its paragraph with the badges: GitHub turns a video link that stands alone into a player and drops the cover. -->
<p align="center">
  <a href="https://github.com/user-attachments/assets/c2258c93-4f4e-4873-91e0-d5c89a9f13e8"><img src="docs/media/video-cover.png" width="760" alt="Watch the video: PolyglotSpeech, speech to text in three languages"></a><br><br>
  <a href="https://github.com/MuhammedCanOzkesemen/polyglotspeech/actions/workflows/ci.yml"><img src="https://github.com/MuhammedCanOzkesemen/polyglotspeech/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="https://github.com/MuhammedCanOzkesemen/polyglotspeech/actions/workflows/codeql.yml"><img src="https://github.com/MuhammedCanOzkesemen/polyglotspeech/actions/workflows/codeql.yml/badge.svg?branch=main" alt="CodeQL"></a>
</p>

Speak into a web page or open a recording, get a checked text, correct it, copy or download it. The project measures before it decides: every number
here links to a stored run, and results that failed are reported too.

The demo needs no account and works on a computer or a phone. Recordings are sent to Hugging Face, transcribed in memory and not stored by the program
([privacy](docs/privacy.md)). Please say nothing personal.

> **Status: public preview.** Version 0.1.0 is not released, because its trials with everyday sentences on real devices are postponed
> ([criteria](docs/acceptance-v0.1.0.md)). It is made for sentences. Two trials with a native Polish speaker **missed their limits**:
> 21 of 40 single words were right, and one of four sentences was incomplete ([trials](docs/short-words.md#10-the-second-trial)).

## What was built here

The two speech models are open models of [Cohere](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) and
[turkish-sa-asr](https://huggingface.co/turkish-sa-asr/bitig-large-v1.0). They were **chosen and not trained** by this project. Its own work is what surrounds them:

| Work | What came of it |
|---|---|
| **Evaluation** with rules written down before each run, one text normaliser, paired bootstrap intervals and a locked test split | two models chosen out of six by their errors, and changes rejected that looked good at first ([method](docs/evaluation-plan.md), [all experiments](docs/experiments.md)) |
| **Speech detection before the model** | the Turkish model wrote a text for all 257 recordings of noise and silence; now only 19 of them reach a model ([study](docs/voice-detection.md)) |
| **Search for a cause:** why short Polish answers were lost | with 5 s of silence around them, 32 instead of 11 of 40 words are right ([analysis](docs/short-answers.md)) |
| **LoRA fine-tuning** of Whisper-small on a free GPU, with a diagnosis afterwards | better on its own kind of data, worse on audiobooks, so it was **rejected** ([diagnosis](docs/e1-diagnosis-plan.md)) |
| **Product:** page in three languages, server, command line, container | used by real browsers with a recorded voice on every change ([page](docs/web-studio.md), [security review](docs/security-review.md)) |
| **Demo** on a free GPU that goes on with the processor when the free time is used up | public as a preview since 29 December 2026; every deployment waits for an approval, and no token is stored ([demo](docs/public-demo.md)) |

## Results

Word error rate (WER) on the **FLEURS test set**, read sentences, one Tesla T4. The set was used once, on 29 December 2026, after the models, the settings
and the [limit](docs/acceptance-v0.1.0.md) had been fixed. Lower is better, and the second lines are 95% intervals:

| | Recordings | Whisper-small, first baseline | Whisper large-v3 | **In the product** | Points against large-v3 | Model |
|---|---:|---:|---:|---:|---:|---|
| Polish | 758 | 16.74% | 4.53% | **2.83%**<br>2.28 to 3.49 | -1.71<br>-2.16 to -1.26 | [Cohere Transcribe 2](docs/cohere-comparison-plan.md#8-result) |
| English | 647 | 7.00% | 4.66% | **3.67%**<br>3.17 to 4.19 | -0.98<br>-1.31 to -0.67 | the same model |
| Turkish | 743 | 14.26% | 5.44% | **4.55%**<br>3.91 to 5.23 | -0.89<br>-1.38 to -0.43 | [Bitig Large 1.0](docs/engine-comparison.md#2-accuracy) |

The product makes fewer mistakes than large-v3 in all three languages, and no interval of the difference includes zero. The intervals are a paired bootstrap
over whole sentences, because several people read the same one. All transcripts and counts: [stored run](results/final-test-da5dfc805eea).

- **These are read sentences and no promise for everyday speech.** See the weaknesses below.
- FLEURS is public, so the models may have seen parts of it in their own training. Bitig was trained on the training part of FLEURS. On independent Turkish
  media recordings it has 14.69%, against 17.75% for large-v3.
- Validation data had chosen the models, with 2.76%, 4.08% and 5.90%. The lead over large-v3 there was 2.36 points in Polish, 0.70 in English and 1.39 in Turkish.

**Time** from the recording to the checked text, all models loaded, one user, seconds ([source](docs/robustness-result.md#7-time-and-memory)):

| Tesla T4 | Median | 95th percentile |
|---|---:|---:|
| Polish | 0.94 | 2.17 |
| English | 0.74 | 1.49 |
| Turkish | 0.88 | 1.17 |

All three models together use 8.3 GB of the GPU. With four users at once the medians are 3.6 to 3.9 s, because one model works at a time.

**Where it is still weak**

| Situation | Result | Source |
|---|---|---|
| English meeting, microphone on the table | 22.0% WER, against 10.4% with a headset | [robustness](docs/robustness-result.md) |
| Single Polish words, native speaker, two real microphones | 21 of 40 right, in both trials | [trials](docs/short-words.md#10-the-second-trial) |
| Single Polish words on four simulated microphones | 150 of 280 right (English 235) | [short sounds](docs/sound-check.md) |
| Coughs, keys and other short sounds | text for 65 of 336 in English and 15 of 336 in Polish; an optional check lowers this to 17 and 6 | [short sounds](docs/sound-check.md) |
| Short Polish commands of 103 people | 281 of 360 exactly right, 12.4% of the words wrong; 6.5% in 1,504 commands of four or more words | [short commands](https://github.com/MuhammedCanOzkesemen/polyglotspeech/pull/39) |
| Single wrong words | not noticed: the model is sure of them, so the page always asks for a look at the text | [robustness](docs/robustness-result.md#5-confidence) |
| Turkish without a GPU | about 9 s of waiting, even for one word | [trial](docs/voice-trial.md) |

## How it works

```mermaid
flowchart LR
  mic([Microphone]) --> page[Page] --> server[Server]
  server --> detect{Is somebody<br>speaking?}
  detect -- no --> none[No text]
  detect -- yes --> model[Cohere: pl, en<br>Bitig: tr]
  model --> checks[Checks] --> text[Text with notes]
```

- **Silence does not become text.** A detector decides whether somebody speaks. Without it, Bitig wrote a text for all 257 recordings of noise and
  silence ([measurement](docs/voice-detection.md)). The present setting, which also hears short answers, lets 19 of them through.
- **Short answers are kept.** "Tak" in a quiet room was often lost. The reason was found and repaired ([short answers](docs/short-answers.md)).
- **Nothing is stored.** Sound and text stay in memory and never reach a log.
- **Notes instead of a score.** A text that looks incomplete, repeated or uncertain gets a note. It is never changed.
- **No text is lost on the page.** It is available in Polish, English and Turkish. Corrections survive a new recording, a busy server and a wrong button.
  It takes WAV, MP3 and M4A files as well, and works in Chrome, Safari and Firefox ([page](docs/web-studio.md)).

Design, reasons and limits: [ARCHITECTURE.md](ARCHITECTURE.md).

## Try it

With Docker and 16 GB of memory, for Polish and English:

```bash
git clone https://github.com/MuhammedCanOzkesemen/polyglotspeech.git && cd polyglotspeech
docker compose up        # then open http://localhost:8000/
```

Without Docker on Linux, for example in a GitHub codespace:

```bash
bash scripts/trial.sh pl en      # one 4 GB model for both languages
bash scripts/trial.sh tr         # Turkish has its own model
```

Both use the locked packages and pinned models, download 4 GB at the first start, and run on a processor: a Polish sentence takes about 2 to 4 seconds.
There is no login. The page can be opened only on the same machine, and a public address needs encryption and access control in front of it.

- [How to show it in five minutes](docs/demo.md)
- [Running it, and what to do when something goes wrong](docs/deployment.md)

One recording on the command line (needs a GPU for the default model):

```bash
polyglotspeech transcribe recording.wav --lang pl
```

## What was learned

| Question | Answer |
|---|---|
| Does fine-tuning Whisper-small on 9 hours help Polish? | **No.** Better on the same kind of data (not significant), **worse** on audiobooks: +2.61 points (1.77 to 3.52). The model was rejected ([analysis](docs/evaluation-results.md)) |
| Which model? | On validation data, Cohere beat large-v3 by 2.36 points in Polish (1.65 to 3.12), and by 20 points with other people talking ([comparison](docs/cohere-comparison-plan.md#8-result)) |
| Does cutting silence help? | It cost up to 2.6 points in difficult English. The detector now only decides and cuts nothing from sentences ([study](docs/voice-detection.md)) |
| Does a second listening stop invented words? | Yes, but in a telephone band it lost more than half of the right Polish answers, 65 to 29. It was built, measured and switched off ([silence](docs/silence.md)) |
| Which engine? | All keep the accuracy. transcribe.cpp is five times as fast in Polish, but gives no confidence ([engines](docs/engine-comparison.md)) |
| Can names, places and dates be marked in the text? | **Not well enough.** F1 0.622 in Polish and 0.662 in English against a limit of 0.70. It is not in the product ([#35](https://github.com/MuhammedCanOzkesemen/polyglotspeech/pull/35)) |
| Does fine-tuning a small model help short Polish commands? | **Not enough.** 8.0% fewer wrong words against a limit of 10%, and more invented text. Three of eight criteria were missed ([#44](https://github.com/MuhammedCanOzkesemen/polyglotspeech/pull/44)) |
| Do louder sound and a second attempt help short Polish commands? | **Not shown.** On 1,859 other recordings 17 were repaired and 11 broken, and more sounds became text. Both were removed ([#39](https://github.com/MuhammedCanOzkesemen/polyglotspeech/pull/39)) |

All experiments, also those outside the product: [docs/experiments.md](docs/experiments.md). The first candidate for the next version is live text in Polish
([#42](https://github.com/MuhammedCanOzkesemen/polyglotspeech/pull/42)).

## Reproduce a result

GPU work runs in free Kaggle notebooks that install a pinned commit. Each run stores its settings, versions, hardware and every error count.

| Notebook | Question |
|---|---|
| [baseline_eval](notebooks/baseline_eval.ipynb) | the first baseline |
| [model_comparison](notebooks/model_comparison.ipynb), [cohere_comparison](notebooks/cohere_comparison.ipynb) | which model |
| [engine_comparison](notebooks/engine_comparison.ipynb) | which engine, and the Turkish model |
| [robustness](notebooks/robustness.ipynb), [voice_detection](notebooks/voice_detection.ipynb) | noise, rooms, accents, silence |
| [train_e1](notebooks/train_e1.ipynb), [day4_eval](notebooks/day4_eval.ipynb) | fine-tuning and its comparison |
| [final_test](notebooks/final_test.ipynb) | the final test, run once |

All runs: [results/README.md](results/README.md). The test split is refused unless `--final-test` is given.

## Development

Python 3.12 or 3.13 and [uv](https://docs.astral.sh/uv/):

```bash
uv sync                          # locked dependencies; --extra asr for the models
uv run ruff check . && uv run ruff format --check .
uv run python -m mypy            # strict
uv run pytest
uv run pip-audit                 # known vulnerabilities
bash scripts/check-secrets.sh    # before every push
```

On 29 December 2026 there were 764 tests, and they ran 98.8% of the code of the package. All of this runs in GitHub Actions on every pull request, together with a real Chrome that uses the page with a recorded voice
([check-app.mjs](tools/check-app.mjs)). The [container](.github/workflows/container.yml) is built and used in the same way. `requirements/notebook-constraints.txt` is generated from `uv.lock`; after a dependency update run
`bash scripts/export-notebook-constraints.sh`. On the maintainer's Windows machine no Python is run, because Smart App Control blocks unsigned
libraries; see [AGENTS.md](AGENTS.md).

## Documents

| | |
|---|---|
| Design | [ARCHITECTURE.md](ARCHITECTURE.md) |
| All experiments and their results | [experiments.md](docs/experiments.md) |
| How results are judged | [acceptance-v0.1.0.md](docs/acceptance-v0.1.0.md), [evaluation-plan.md](docs/evaluation-plan.md), [robustness-plan.md](docs/robustness-plan.md) |
| Page, demo, operation | [web-studio.md](docs/web-studio.md), [demo.md](docs/demo.md), [deployment.md](docs/deployment.md) |
| Security and privacy | [SECURITY.md](SECURITY.md), [security-review.md](docs/security-review.md), [privacy.md](docs/privacy.md) |
| The public demo on Hugging Face | [public-demo.md](docs/public-demo.md) |
| Trials with people | [device-trial.md](docs/device-trial.md) (next), [voice-trial.md](docs/voice-trial.md), [polish-trial.md](docs/polish-trial.md) |
| Fine-tuning | [training-plan.md](docs/training-plan.md), [e1-diagnosis-plan.md](docs/e1-diagnosis-plan.md) |
| What is left for version 0.1 | [release-plan.md](docs/release-plan.md) |
| What was planned at first | [quality-roadmap.md](docs/quality-roadmap.md) |
| Rules for AI-assisted development | [AGENTS.md](AGENTS.md) |

## Video

The [video](https://github.com/user-attachments/assets/c2258c93-4f4e-4873-91e0-d5c89a9f13e8) ([file](docs/media/polyglotspeech-demo.mp4)) shows the public demo, filmed on 29 December 2026 without an account. Its texts and response times are real answers of the
demo, all computed on the processor. The waiting time is shortened in English and Turkish, and the picture says so. The sentences are recordings from FLEURS that were known to be
transcribed correctly, so they show how the product works and not how accurate it is. [English subtitles](docs/media/polyglotspeech-demo.srt).

## Licences

The code is MIT ([LICENSE](LICENSE)). Models and data are downloaded from pinned sources and are not in this repository.

| Data | Licence | Used for |
|---|---|---|
| [FLEURS](https://huggingface.co/datasets/google/fleurs) (Conneau et al., 2022) | CC BY 4.0 | evaluation, training of E1, voices in the video (volume changed, silence cut) |
| [MLS](https://huggingface.co/datasets/facebook/multilingual_librispeech) (Pratap et al., 2020) | CC BY 4.0 | Polish audiobooks, evaluation |
| [MediaSpeech](https://www.openslr.org/108/) (Kolobov et al., 2021) | CC BY 4.0 | Turkish, evaluation |
| [AMI](https://huggingface.co/datasets/edinburghcstr/ami), [EdAcc](https://huggingface.co/datasets/edinburghcstr/edacc) | CC BY 4.0, CC BY-SA 4.0 | English meetings and accents, evaluation |
| [Multilingual Spoken Words](https://huggingface.co/datasets/MLCommons/ml_spoken_words) | CC BY 4.0 | single words, evaluation |
| [RIRS_NOISES](https://www.openslr.org/28/) (Ko et al., 2017) | Apache 2.0 | noise and rooms |
| [Speech-MASSIVE](https://huggingface.co/datasets/FBK-MT/Speech-MASSIVE) | CC BY-NC-SA 4.0 | Polish commands, evaluation only, never training |

Models: [docs/model-licences.md](docs/model-licences.md). The network of the speech detector is adapted from Silero VAD (MIT):
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
