# Results

Each directory is one run on a GPU notebook; its name ends with the code commit (first 12
characters).

## Evaluation runs

Produced by [notebooks/baseline_eval.ipynb](../notebooks/baseline_eval.ipynb) with
`polyglotspeech eval`; the name gives the split. Per language:

- `summary.json`: configuration (model, dataset and normaliser versions, decoding), environment
  (Python, GPU, package versions, installed commit) and corpus metrics.
- `utterances.jsonl`: one line per utterance with raw and normalised reference and hypothesis,
  word and character error counts. Utterances are keyed by `row_index`, the row's position in
  the pinned FLEURS Parquet file; `sample_id` repeats for different speakers of one sentence.

`pip-freeze.txt` lists every package installed in the notebook environment.

| Run | Split | Hardware | Code commit |
|---|---|---|---|
| `baseline-validation-36d303948781` | validation | Kaggle, Tesla T4, PyTorch 2.11.0+cu130 | `36d3039` |

## Training smoke tests

Produced by [notebooks/train_smoke.ipynb](../notebooks/train_smoke.ipynb) with
`polyglotspeech train` and `configs/smoke_lora_pl.toml` (20 steps on 320 utterances, 32
validation utterances, a stop after step 10 and a resume from the Hub in a new process). They
check the training pipeline's mechanics before a real run; their WER is not a result.

- `checks.json`: the notebook's gates and the values they were computed from.
- `run_info.json`: the configuration, environment, best checkpoint and the full log history
  (losses, gradient norms, learning rates, validation metrics, peak GPU memory).
- `pip-freeze.txt`: every package installed in the notebook environment.

| Run | Gates | Peak GPU memory | Hardware | Code commit |
|---|---|---|---|---|
| `smoke-lora-pl-56b0ed820704` | 10 / 10 passed | 5.48 GB | Kaggle, Tesla T4, PyTorch 2.11.0+cu130 | `56b0ed8` |

Two earlier smoke runs are described in
[docs/training-plan.md](../docs/training-plan.md#gpu-memory-smoke-test-run-1): the first ran
out of memory, the second exposed three bugs that `56b0ed8` fixes.

## Training runs

Produced by [notebooks/train_e1.ipynb](../notebooks/train_e1.ipynb) with `polyglotspeech train`;
same files as the smoke tests. Checkpoints and the adapter are in a private Hugging Face
repository.

| Run | Config | Outcome | Step-0 WER | Best WER (selection) | Peak GPU memory | Code commit |
|---|---|---|---|---|---|---|
| `e1-lora-pl-be8069939ee0` | `configs/e1_lora_pl.toml` | `improved` | 17.25% | 16.11% (step 300) | 5.59 GB | `be80699` |

The best WER was measured on the split that selected the checkpoint, so it is optimistic. In
`checks.json`, `baseline_wer` is the Day 2 evaluation run (17.27%), `step0_wer` the same model
evaluated by the training pipeline.

## Model comparisons

Produced by [notebooks/day4_eval.ipynb](../notebooks/day4_eval.ipynb): the base model and the E1
adapter on FLEURS Polish validation and MLS Polish dev, in one session.

- `fleurs/` and `mls/`: one evaluation run per model (`base`, `e1`), files as above. In MLS,
  `sample_id` numbers a block of 10 consecutive segments.
- `compare-*.json`: bootstrap intervals and error analysis. The error categories are approximate.
- `bench-*.json`: speed and peak GPU memory for batch sizes 1 and 16.
- `checks.json`: mechanical checks, adapter commit and conclusions.

| Run | FLEURS | MLS | Code commit |
|---|---|---|---|
| `day4-evaluation-d58fe082f5f4` | inconclusive (-1.11 points) | worse (+2.61 points) | `d58fe08` |

The `repetition` lists in these files miss 4 looping E1 outputs on MLS (rows 63, 335, 351 and 408);
see [docs/evaluation-results.md](../docs/evaluation-results.md).

## Diagnosis of E1

Produced by [notebooks/e1_diagnosis.ipynb](../notebooks/e1_diagnosis.ipynb): the base model, E1, its
checkpoints (`step-*`) and its adapter at reduced strength (`scale-*`, in percent) on FLEURS Polish
validation and MLS Polish dev, in one session. Files as in the model comparisons; `checks.json` also has
the success criteria per variant.

| Run | Meets the success criteria | Code commit |
|---|---|---|
| `e1-diagnosis-4aeb05d04430` | `scale-25` only | `4aeb05d` |

Reading and limits: [docs/e1-diagnosis-plan.md](../docs/e1-diagnosis-plan.md#6-result).

## Model comparison (experiment B)

Produced by [notebooks/model_comparison.ipynb](../notebooks/model_comparison.ipynb): Whisper small, medium,
large-v3 and large-v3-turbo on five sets, in one session. Files as in the model comparisons, plus:

- `nonspeech-*.json`: every output for 57 generated clips without speech, per language. `clips_with_text` counts
  clips with at least one word after normalisation, so an output of "." is not counted.
- `proposal.json`: mechanical checks and what the selection rule proposes.

| Run | Proposal of the rule | Finalists | Code commit |
|---|---|---|---|
| `model-comparison-8662d1cd95b0` | large-v3 (accuracy) | large-v3 and large-v3-turbo | `8662d1c` |

Reading and limits: [docs/model-comparison-plan.md](../docs/model-comparison-plan.md#8-result).

## Cohere Transcribe 2 against Whisper (experiment B2)

Produced by [notebooks/cohere_comparison.ipynb](../notebooks/cohere_comparison.ipynb): Cohere Transcribe 2, large-v3
and large-v3-turbo on the Polish and English sets, in one session. Files as in experiment B, plus:

- `memory-*.json`: memory of a complete system with all its models loaded at the same time.
- `pl-fleurs-fp32/` and `compare-precision.json`: Cohere in FP32, to check FP16.

| Run | Proposal of the rule | Code commit |
|---|---|---|
| `cohere-comparison-4bc1009d719e` | Cohere for Polish and English next to either finalist (accuracy) | `4bc1009` |

Reading and limits: [docs/cohere-comparison-plan.md](../docs/cohere-comparison-plan.md#8-result).

## Engines, waiting time and the Turkish model (experiment C3)

Produced by [notebooks/engine_comparison.ipynb](../notebooks/engine_comparison.ipynb). One directory per set and `model@engine`, files as
above, plus:

- `system-*.json`: waiting time of a complete system per language, length and number of users, with memory and loading time.
- `wrong-language-*.json`: every output for the right and for a wrong spoken language, with warnings and confidence.
- `proposal.json`: mechanical checks and what the rules propose.

| Run | Proposal of the rules | Code commit |
|---|---|---|
| `engine-comparison-c847e89c13c9` | Bitig for Turkish; transcribe.cpp, which has no FP16 file of Bitig | `c847e89`, accuracy `fd9fb64` |

Reading and limits: [docs/engine-comparison.md](../docs/engine-comparison.md).

## Noise, rooms, distance and accents (experiment C1)

Produced by [notebooks/robustness.ipynb](../notebooks/robustness.ipynb). One directory per set, `model@engine` and condition; `+voice-detection` means that the
model received only the detected speech. Files as above, plus:

- `judge-*.json`: the decision of the rule for one comparison. `confidence-*.json`: the value of the confidence. `language-*.json`: language detection.

| Run | Proposal of the rules | Code commit |
|---|---|---|
| `robustness-317c2f60e5d5` | Cohere and Bitig stay; no system, because voice detection loses speech in English | `317c2f6` |

Reading and limits: [docs/robustness-result.md](../docs/robustness-result.md).

## Settings of the voice detection

Produced by [scripts/vad_study.py](../scripts/vad_study.py) in GitHub Actions with commit `5443fdc`. `voice-detection-study-5443fdc2ec87` has one file per set: missed speech
per setting, and agreement with the texts of C1. `sounds.json` counts sounds that are taken for speech. Reading:
[docs/voice-detection.md](../docs/voice-detection.md).

## Live text from Cohere

Produced by [notebooks/live_preview.ipynb](../notebooks/live_preview.ipynb): `live-preview-e723fe9ec99e`, Kaggle, Tesla T4,
commit `e723fe9`. Only totals are stored; the transcripts stay out because one data set is not for
commercial use. Reading: [docs/live-preview-result.md](../docs/live-preview-result.md).

`live-confirmation-a25ee4c0737b` is the confirmation of one Polish setting on other recordings, produced by
[notebooks/live_confirmation.ipynb](../notebooks/live_confirmation.ipynb) on a Tesla T4, commit `a25ee4c`. Reading:
[docs/live-confirmation-result.md](../docs/live-confirmation-result.md).

## Licences

Reference transcriptions (`reference`, `reference_normalized`) come from
[FLEURS](https://huggingface.co/datasets/google/fleurs) (Conneau et al., 2022), licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), or from
[MLS](https://huggingface.co/datasets/facebook/multilingual_librispeech) (Pratap et al., 2020), also
CC BY 4.0, or from [MediaSpeech](https://www.openslr.org/108/) ((Kolobov et al., 2021), also CC BY 4.0, or from
[AMI](https://huggingface.co/datasets/edinburghcstr/ami) (Carletta, 2007), also CC BY 4.0, or from [EdAcc](https://huggingface.co/datasets/edinburghcstr/edacc) (Sanabria et al., 2023),
licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), which also applies to the files in `robustness-*/edacc`; normalised forms are modified by this project's normaliser. Hypotheses were produced by
OpenAI's [whisper-small](https://huggingface.co/openai/whisper-small),
[medium](https://huggingface.co/openai/whisper-medium) and
[large-v3](https://huggingface.co/openai/whisper-large-v3) (Apache-2.0) and
[large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo) (MIT),
and by Cohere's [cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) (Apache-2.0)
and [bitig-large-v1.0](https://huggingface.co/turkish-sa-asr/bitig-large-v1.0) (Apache-2.0). No audio is included. Training adapters are stored in a private Hugging Face repository, not here.
