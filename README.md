# PolyglotSpeech

Speech recognition and language analysis for **Polish**, **English** and **Turkish**.

PolyglotSpeech transcribes speech with Whisper, then extracts named entities, part-of-speech
tags and keywords from the transcript. Polish ASR is improved with LoRA fine-tuning, and every
result is measured on held-out data.

> **Status:** work in progress (day 1 of 10). Sections marked *pending* are filled in only
> when the corresponding result has actually been measured.

## Results

| Language | Model | WER | CER |
|---|---|---|---|
| Polish | Whisper-small (baseline) | *pending* | *pending* |
| Polish | Whisper-small + LoRA | *pending* | *pending* |
| English | Whisper-small (baseline) | *pending* | *pending* |
| Turkish | Whisper-small (baseline) | *pending* | *pending* |

Evaluation data: FLEURS test split. Methodology: see [ARCHITECTURE.md](ARCHITECTURE.md#6-evaluation-methodology).

## Live demo

*Pending (day 8).*

## Quick start

Requirements: Python 3.12 and [uv](https://docs.astral.sh/uv/).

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

## Development

```bash
uv sync                          # install locked dependencies
uv run ruff check .              # lint
uv run ruff format --check .     # formatting
uv run python -m mypy            # type check (strict)
uv run pytest                    # tests with coverage
uv run pip-audit                 # dependency vulnerability scan
uv run python -m pre_commit install   # run all checks before every commit
```

The pre-commit hooks call `uv`, so `uv` must be on `PATH`. On Windows, if uv was installed
with `pip install --user uv`, add `%APPDATA%\Python\Python312\Scripts` to the user `PATH`.

Tools are started with `python -m` where possible. On Windows machines with Smart App
Control, freshly generated `.exe` launchers in `.venv\Scripts` (such as `mypy.exe`) can be
blocked, while `python -m <tool>` runs the same code.

## Project documents

- [ARCHITECTURE.md](ARCHITECTURE.md) — design, data flow, evaluation and security decisions
- [AGENTS.md](AGENTS.md) — rules for AI-assisted development in this repository

## Data and licences

- [FLEURS](https://huggingface.co/datasets/google/fleurs) — Conneau et al., 2022, licensed
  under CC-BY-4.0. Revision pinned in `src/polyglotspeech/data/fleurs.py`.
- [Whisper](https://github.com/openai/whisper) — MIT.
- This project is licensed under the MIT licence. See [LICENSE](LICENSE).
