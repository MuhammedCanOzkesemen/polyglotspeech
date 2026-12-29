# Architecture

What the system is today, and why. Results are in the [README](README.md); history is in [docs](docs). Things that do not exist yet are only in section 9.

## 1. Purpose

| Goal | How it is judged |
|---|---|
| A correct text for one spoken sentence or answer, up to 60 s, in Polish, English or Turkish | WER on data that the models were not tuned on here |
| No text when nobody speaks | share of silent and noisy recordings that get a text |
| The user notices mistakes | notes for suspicious texts, and always a request to check |
| No personal data left behind | nothing is written to a disk or a log |

**Not goals:** many users at once, stored transcripts, recognising who speaks, other languages.

## 2. The path of a recording

```mermaid
flowchart TB
  subgraph browser [Browser]
    mic[Microphone, 16-bit WAV<br>browser processing off] ~~~ shown[Text, notes, times<br>earlier texts in memory only]
  end
  subgraph server [Server, one process]
    entry[Host, size, type, language<br><i>web/server.py</i>] --> read[Signature, decode, mono, 16 kHz<br><i>pipeline/audio.py</i>]
    read --> speech{Is somebody speaking?<br><i>pipeline/speech.py</i>}
    speech -- "short speech, if switched on" --> sound{Speech or a cough?<br><i>pipeline/soundcheck.py</i>}
    speech -- yes --> router[Model of the language<br><i>asr/router.py</i>]
    sound -- speech --> router
    router --> cohere[Cohere Transcribe 2<br>Polish, English]
    router --> bitig[Bitig Large 1.0<br>Turkish]
    cohere & bitig --> checks[Suspicious text? Notes<br><i>pipeline/checks.py</i>]
  end
  mic -- "POST api/transcribe" --> entry
  checks -- JSON --> shown
  speech -- no --> shown
  sound -- no --> shown
```

`SpeechPipeline` ([core.py](src/polyglotspeech/pipeline/core.py)) is this path without a network. The page, the command line and the tests share it.

| Step | Behaviour |
|---|---|
| Speech detection | Silero VAD. Speech counts from 0.1 s. With less than 1.5 s of speech the model gets only the speech; otherwise the whole recording. Without speech no model is called |
| Sound check | off by default, `--sound-check en`. Judges only speech under 1.5 s |
| Recognition | one model at a time answers; requests take turns |
| Checks | too few or too many words for the length, repetition, another alphabet, very short speech. A text is marked and never changed |

## 3. Models

| Language | Model | Engine | Why |
|---|---|---|---|
| Polish, English | Cohere Transcribe 2 | transformers, FP16 on a GPU | fewest errors in every condition measured; hardly invents text in silence and steady noise; gives a confidence |
| Turkish | Bitig Large 1.0 | CTranslate2 | 3 points better than large-v3 on independent media recordings, 1.4 on FLEURS. This engine answered in 0.84 s instead of 1.47 s (median, measured with large-v3) |

Every model is pinned to a commit and loaded without remote code. The language is chosen by the user: one switch is more reliable than a guess for
a short answer. Whisper models stay available for comparison.

## 4. Decisions and their evidence

| Decision | Alternative | Evidence |
|---|---|---|
| Two model families | Whisper for everything, simpler to run | 2.36 points fewer errors in Polish; price: two code paths, 8.4 GB on the GPU for all three languages in the measured pair ([comparison](docs/cohere-comparison-plan.md#8-result)) |
| The detector decides, but does not cut sentences | cut all silence | cutting cost up to 2.6 points in difficult English ([study](docs/voice-detection.md)) |
| Short answers are cut out | whole recording | with 5 s of silence, Cohere wrote 11 of 40 Polish words correctly; cut out, 32 ([short answers](docs/short-answers.md)) |
| No confidence on the page | show a percentage | 293 of 297 texts with one wrong word had 0.90 or more. The number would be trusted too much |
| Transformers for Cohere | transcribe.cpp, five times as fast in Polish | it gives no confidence, which marks uncertain texts ([engines](docs/engine-comparison.md)) |
| No fine-tuned model in use | the adapter of E1 | worse on audiobooks by 2.61 points ([analysis](docs/evaluation-results.md)) |
| Server from the standard library | FastAPI | one page and two calls need no framework and no further dependency. To be revised for a public service |
| Texts stay on the page, in memory | a history on the server | nobody loses a correction, and nothing has to be protected or deleted |
| Page without a framework | React and a build | eight small files, strict security headers, tested in real browsers |

## 5. Code

| Package | Responsibility |
|---|---|
| `languages` | the languages and their settings, in one place |
| `asr` | models, engines, confidence, one entrance for all languages |
| `pipeline` | from an encoded recording to a checked text |
| `web` | the page in three languages and its server |
| `text` | normalisation for the evaluation |
| `data` | readers for public data at pinned revisions |
| `eval` | error counts, intervals, and the rules that choose models |
| `train` | LoRA fine-tuning of Whisper |
| `cli` | commands for all of it |

The [container](Dockerfile) holds the package with the engines of all languages, but no model.

`scripts/` holds studies that ran once, `notebooks/` the GPU runs, `results/` their numbers, `tools/` the browser test and the recorder. Notebooks contain no
logic of their own: they install a commit and call the package.

### The demo on Hugging Face

The same page and the same pipeline, in a [public Space](https://muhammedozkesemen-polyglotspeech.hf.space) ([details](docs/public-demo.md)):

```mermaid
flowchart LR
  visitor[Page] --> front[Only known addresses<br><i>demo/front.py</i>]
  front --> gpu{Does the visitor<br>get a GPU?}
  gpu -- yes --> zero[Pipeline on ZeroGPU<br><i>demo/app.py</i>]
  gpu -- no --> spare[The product itself<br>on the processor<br><i>demo/spare.py</i>]
  zero --> answer[Checked text]
  spare --> answer
```

The processor has a process and a queue of its own. ZeroGPU changes PyTorch in the process of the demo, and visitors who wait for the processor must not
take the places of those with GPU time. GitHub brings `main` to the Space after the approval of the owner, without a stored token.

**Dependencies.** The core needs no PyTorch. `--extra asr` adds the models, `--extra train` the fine-tuning, and
[requirements/engines.txt](requirements/engines.txt) the faster engines. Everything is locked.

## 6. Evaluation

- **Data roles.** Training data never evaluate. Validation data choose. **The test split is used once, at the end**, and the program refuses it without `--final-test`.
- **One normaliser** for the reference and all models. WER and CER are corpus values, counted with jiwer.
- **Rules before results.** Limits are written down before a run. A result found afterwards is called a hypothesis and needs its own confirmation.
- **Uncertainty.** 95% intervals from a paired bootstrap over sentences or speakers, not over single recordings.
- **Same conditions.** Models are compared in one session on one GPU. A run counts only if its mechanical checks pass.
- **Reproducible.** Commit, model and data revisions, seed, versions and hardware are stored with every result.

Method in detail: [evaluation-plan.md](docs/evaluation-plan.md).

## 7. Security and privacy

A recording is untrusted input and personal data.

| Control | State |
|---|---|
| Size (25 MB) and length (60 s), file signature before decoding | in place |
| At most four requests read or wait at once, 64 connections, 120 s for a recording | in place |
| Only known names of the server are answered, against foreign pages that point to this computer | in place |
| Sound and text only in memory; neither requests nor addresses of visitors are logged; errors name only their type | in place |
| Content-Security-Policy without foreign sources, no framing, no referrer, no caching | in place |
| No remote code from model pages; pinned commits | in place |
| Locked packages, vulnerability scan and secret scan in CI, Dependabot | in place |
| Listens on 127.0.0.1 only | default |
| **Login, encryption, limit per user** | **missing.** Needed in front of the server before any public address |
| Container without root rights and capabilities, on a read-only file system | in place with `compose.yaml` |

Findings and repairs: [security-review.md](docs/security-review.md). Operation: [deployment.md](docs/deployment.md).

Recordings of our own voices are never uploaded and never committed. Datasets with a non-commercial licence are used to evaluate and never to train.

## 8. Known limits

- A distant microphone doubles the errors in English meetings. For Polish and Turkish it was only simulated.
- Short sounds such as a cough can still become a word: 65 of 336 in English, 15 of 336 in Polish.
- Single Polish words are the weakest case: 150 of 280 right on simulated microphones.
- Wrong single words are not detected.
- All Polish sentences measured so far are read aloud. Spontaneous Polish is not measured.
- One request at a time is transcribed, so waiting times grow with the number of users.
- The page is tested in Chrome with real models, and in Firefox and Safari with prepared answers. On a real iPhone it was tried by hand, and accuracy there is not measured ([page](docs/web-studio.md)).
- Without a GPU, Cohere needs up to 13.5 GB of memory.

## 9. Not built yet

None of these is part of the product. Live text is still an open proposal; the other pull requests are closed, and their branches stay.

| Topic | State | Pull request |
|---|---|---|
| Live text in Polish | one setting is confirmed on new recordings; an option that is off by default; the running product met every limit on a GPU with one user | [#34](https://github.com/MuhammedCanOzkesemen/polyglotspeech/pull/34), [#42](https://github.com/MuhammedCanOzkesemen/polyglotspeech/pull/42) |
| Names, places and dates in the text | measured, **below the limit**: F1 0.62 in Polish and 0.66 in English against 0.70 | [#35](https://github.com/MuhammedCanOzkesemen/polyglotspeech/pull/35), [#41](https://github.com/MuhammedCanOzkesemen/polyglotspeech/pull/41) |
| Repairs for short Polish commands (equal loudness, second attempt) | measured on 1,859 recordings, **rejected** and removed | [#39](https://github.com/MuhammedCanOzkesemen/polyglotspeech/pull/39) |
| Polish fine-tuning of the small Cohere model | trained and measured, **not enough**: 8.0% fewer wrong words against a limit of 10%, and more invented text | [#31](https://github.com/MuhammedCanOzkesemen/polyglotspeech/pull/31), [#36](https://github.com/MuhammedCanOzkesemen/polyglotspeech/pull/36), [#44](https://github.com/MuhammedCanOzkesemen/polyglotspeech/pull/44) |
| C++ ring buffer for live sound | works and is tested; no practical gain over Python was measured | [#30](https://github.com/MuhammedCanOzkesemen/polyglotspeech/pull/30) |
| Faster Turkish without a GPU | works as an option | [#26](https://github.com/MuhammedCanOzkesemen/polyglotspeech/pull/26) |

The first plan of this project named FastAPI, Gradio, spaCy and a Whisper model for all languages. Measurements led elsewhere; section 4 says where and why.
