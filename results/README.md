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

## Licences

Reference transcriptions (`reference`, `reference_normalized`) come from
[FLEURS](https://huggingface.co/datasets/google/fleurs) (Conneau et al., 2022), licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); normalised forms are modified by
this project's normaliser. Hypotheses were produced by
[openai/whisper-small](https://huggingface.co/openai/whisper-small) (Apache-2.0). No audio is
included. Training adapters are stored in a private Hugging Face repository, not here.
