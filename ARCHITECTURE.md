# PolyglotSpeech — Architecture

PolyglotSpeech is an end-to-end speech recognition (ASR) and natural language processing (NLP)
system for **Polish**, **English** and **Turkish**. It transcribes speech, then extracts named
entities, part-of-speech tags and keywords from the transcript.

The project is built to be measurable: every claim in the README is backed by a reproducible
evaluation run.

---

## 1. Goals and non-goals

### Goals
- Measure baseline Whisper-small accuracy (WER/CER) for Polish, English and Turkish.
- Improve Polish ASR with LoRA fine-tuning and report the result honestly,
  with a 95% bootstrap confidence interval.
- Analyse errors (substitutions, deletions, insertions) and robustness to noise.
- Serve the system through a secure FastAPI service and a live Gradio demo.
- Compare inference speed: PyTorch FP16, CTranslate2 INT8 and whisper.cpp (C++).

### Non-goals (explicitly out of scope)
- Experiment tracking platforms (MLflow), summarisation, n-gram LM rescoring.
- Additional datasets (e.g. Common Voice). FLEURS only.
- Fine-tuning English or Turkish.

---

## 2. Languages and model routing

| Language | Code | FLEURS config | ASR model | NLP |
|---|---|---|---|---|
| Polish | `pl` | `pl_pl` | Whisper-small + LoRA (merged) | spaCy `pl_core_news_md` |
| English | `en` | `en_us` | Whisper-small (original) | spaCy `en_core_web_sm` |
| Turkish | `tr` | `tr_tr` | Whisper-small (original) | BERTurk NER + Stanza POS |

English and Turkish share one instance of the original multilingual Whisper-small model.
Polish uses its own fine-tuned model.

---

## 3. Data flow

```
audio (upload / microphone)
  → [1] validation     size, duration, file signature, decodable audio
  → [2] preprocessing  decode in memory, mono, resample to 16 kHz, trim silence (VAD)
  → [3] ASR            routed by language (see section 2)
  → [4] normalisation  language-specific text normalisation
  → [5] NLP            NER, POS tagging, keywords
  → [6] response       JSON (FastAPI) or UI (Gradio)
```

The same text normaliser (step 4) is used for evaluation, so baseline and fine-tuned models
are always scored identically.

---

## 4. Components

| Package | Responsibility | Day |
|---|---|---|
| `polyglotspeech.languages` | Supported languages and their per-language settings | 1 |
| `polyglotspeech.data` | FLEURS download (pinned revision) and sample iteration | 1 |
| `polyglotspeech.text` | Language-specific text normalisation | 2 |
| `polyglotspeech.eval` | WER/CER, S/D/I breakdown, bootstrap CI, noise analysis | 2, 4, 5 |
| `polyglotspeech.asr` | Whisper inference, model routing | 2 |
| `polyglotspeech.training` | LoRA fine-tuning (run on Kaggle T4) | 3 |
| `polyglotspeech.nlp` | NER, POS, keywords per language | 6 |
| `polyglotspeech.api` | FastAPI service with security controls | 7 |
| `app/` | Gradio demo for Hugging Face ZeroGPU | 8 |
| `cpp/` | C++ benchmark program around whisper.cpp | 9 |

### Inference back-ends
| Environment | Back-end | Precision |
|---|---|---|
| Hugging Face ZeroGPU (`@spaces.GPU`) | PyTorch (merged LoRA) | FP16 |
| Docker on CPU | CTranslate2 (faster-whisper) | INT8 |
| Benchmark | PyTorch, CTranslate2, whisper.cpp | FP16 / INT8 / quantised |

---

## 5. Data

- **Dataset:** `google/fleurs` (CC-BY-4.0), Parquet files, configs `pl_pl`, `en_us`, `tr_tr`.
- **Revision pinned:** `70bb2e84b976b7e960aa89f1c648e09c59f894dd`. Changing it requires
  re-running all evaluations.
- **No remote code:** the Parquet files are read directly with `pyarrow`; no dataset loading
  scripts are executed.
- **Split policy:**
  - `train`: fine-tuning only.
  - `validation`: model selection, early stopping, hyper-parameter decisions.
  - `test`: final evaluation only. Never used for any decision.

---

## 6. Evaluation methodology

- Metrics: WER and CER, computed after the shared normaliser.
- Error breakdown: substitutions, deletions, insertions.
- Significance: 95% paired cluster bootstrap confidence interval for the WER difference
  (baseline vs fine-tuned), resampling FLEURS sentences with all their recordings; see
  [docs/evaluation-plan.md](docs/evaluation-plan.md).
- Noise robustness: additive noise at SNR 20, 10, 5 and 0 dB.
- Reproducibility: fixed seeds, pinned dataset and model revisions, locked dependencies,
  YAML training configs, and every result saved as JSON with its configuration.
- Honest reporting: if fine-tuning does not improve WER, the README says so.

---

## 7. Security

| Control | Where |
|---|---|
| Upload size limit, decoded duration and memory limit | API, demo |
| File signature check and real audio decode check | API, demo |
| Concurrency limit, request timeout, rate limiting | API |
| Audio and transcripts are never logged | everywhere |
| In-memory processing; `tmpfs` in Docker; verified by tests | API, Docker |
| Temporary-file behaviour verified separately on ZeroGPU | demo |
| CORS allowlist | API |
| `trust_remote_code=False` for all model and data loading | everywhere |
| Docker runs as non-root with a read-only filesystem | Docker |
| Secrets only from environment variables | everywhere |
| Dependency scanning: `pip-audit` in CI, Dependabot | CI |
| Tests with corrupt and malicious audio files | tests |

---

## 8. Engineering standards

- Python 3.12 (ZeroGPU supports 3.10 and 3.12). PyTorch ≥ 2.8 when introduced.
- `uv` with a committed lockfile; heavy dependencies (PyTorch, transformers) are added
  only on the day they are needed.
- `src/` layout, full type hints, `mypy --strict`, `ruff` lint and format.
- `pytest` with ≥ 80% coverage; unit tests never touch the network.
- CI on every push: lint, format check, type check, tests, dependency audit.
- AI-assisted development follows the rules in `AGENTS.md`.

---

## 9. Ten-day plan

| Day | Work |
|---|---|
| 1 | Repository, tooling, CI, FLEURS loader, README skeleton |
| 2 | Text normalisation, baseline WER/CER + S/D/I for 3 languages, evaluation CLI |
| 3 | Polish LoRA fine-tuning on Kaggle T4 (fallback: Whisper-base) |
| 4 | Fine-tuned results, bootstrap CI, error analysis |
| 5 | Noise robustness analysis |
| 6 | NLP layer for 3 languages |
| 7 | FastAPI with security controls and malicious-input tests |
| 8 | Docker (non-root, read-only, tmpfs), ZeroGPU demo |
| 9 | CTranslate2 INT8 conversion, C++ benchmark, speed table |
| 10 | README, model card, demo video, CV update |

---

## 10. Licences

- FLEURS: CC-BY-4.0 (attribution in README).
- Whisper: code MIT; `openai/whisper-small` weights Apache-2.0.
- Other model licences are recorded in the README when each model is introduced.
