# Evaluation results

Each directory is one evaluation run, produced by
[notebooks/baseline_eval.ipynb](../notebooks/baseline_eval.ipynb) with `polyglotspeech eval`.
Its name gives the split and the code commit (first 12 characters). Per language:

- `summary.json`: configuration (model, dataset and normaliser versions, decoding), environment
  (Python, GPU, package versions, installed commit) and corpus metrics.
- `utterances.jsonl`: one line per utterance with raw and normalised reference and hypothesis,
  word and character error counts. Utterances are keyed by `row_index`, the row's position in
  the pinned FLEURS Parquet file; `sample_id` repeats for different speakers of one sentence.

`pip-freeze.txt` lists every package installed in the notebook environment.

| Run | Split | Hardware | Code commit |
|---|---|---|---|
| `baseline-validation-36d303948781` | validation | Kaggle, Tesla T4, PyTorch 2.11.0+cu130 | `36d3039` |

## Licences

Reference transcriptions (`reference`, `reference_normalized`) come from
[FLEURS](https://huggingface.co/datasets/google/fleurs) (Conneau et al., 2022), licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); normalised forms are modified by
this project's normaliser. Hypotheses were produced by
[openai/whisper-small](https://huggingface.co/openai/whisper-small) (Apache-2.0). No audio is
included.
