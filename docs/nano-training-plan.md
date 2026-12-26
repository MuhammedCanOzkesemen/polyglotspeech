# Nano: plan of the full training

**Status: prepared, not started. The owner decides.** The product and its models are not changed, whatever the result.

The [success criteria](polish-finetuning-feasibility.md) are unchanged. This document fixes what they left open: the exact data, the choice of the checkpoint, and when to stop. It was written before the first training. Steps before it: [GPU trial, clean data, labels](nano-finetuning-preparation.md).

## 1. What happens

[One notebook](../notebooks/nano_training.ipynb) does everything in one go on a free Kaggle T4. It needs no token and uploads nothing.

| Stage | What | Stop if |
|---|---|---|
| Lists | chooses the recordings again and looks again for texts shared with the evaluation | |
| Sound | reads the recordings, keeps only the speech, brings it to one loudness: what Nano hears in use | |
| Labels | the 2B model writes the texts | more than a third of the videos is left out |
| Training | LoRA of rank 16 on encoder and decoder, 4 checkpoints | more than 2% of the steps have no usable gradient |
| Choice | 4 checkpoints, each with strength 0.5 and 1.0, on recordings set aside | none is better than the untrained Nano |
| Table | the eight criteria, **once** | |

Code: [nano_training.py](../scripts/nano_training.py), [nano_evaluation.py](../scripts/nano_evaluation.py). The rules are functions with tests: [mixture.py](../src/polyglotspeech/train/mixture.py), [finetuning.py](../src/polyglotspeech/eval/finetuning.py).

## 2. Data and labels

| Group | Share of the speech | Which label is used |
|---|---:|---|
| Videos | 40% | the 2B model, if at most half of the words differ from Whisper |
| Parliament, books, sentences | 50% | the 2B model, if at most a tenth of the words differs from the human text |
| English (FLEURS) | 10% | as above |

- One pass contains every usable recording of the second group. The other two are drawn up to their share, and nothing is used twice before everything was used once. There are two passes.
- A recording with a pause of two seconds or more is left out: its text cannot be divided.
- The label is what the 2B model wrote, with its punctuation.
- **Why a tenth, and not "the same" as proposed before:** in the rehearsal, none of 12 book recordings had a label equal to the human text. Then this rule was fixed, and 120 other book recordings were measured: if fewer than a third of their hours stay, the limit becomes a tenth for all speech with a human text. **22% of the hours stayed.**

| Hours that stay | the same as the human text | at most a tenth different | Differing words then |
|---|---:|---:|---:|
| Books, 120 recordings | 22% | 65% | 3.5% |
| Parliament, 200 (by words) | 52% | 79% | 2.1% |
| Sentences, 100 (by words) | 71% | 95% | 1.4% |

A part of the differing words are mistakes that Nano may learn. It is less than in the videos (about 4%).
- Steps have at most 16 recordings and 96 s of sound with padding. The trial measured 112 s without a problem. Learning rate 5e-5: up during the first 5%, then down in a line.

## 3. Choice of the checkpoint

| Recordings, never trained on | Reference | Role |
|---|---|---|
| 200 from parliament, 20 other speakers | human text | decides |
| about 960 from 200 other videos | label of the 2B model | decides |
| about 190 English, 110 other sentences | human text | guard |

**Rule:** a candidate is out if parliament or English is more than 0.3 points worse than the untrained Nano. For the others: errors as a share of the errors of the untrained Nano, mean of parliament and videos. The lowest wins, if it is below 1.

Eight candidates are compared, so the winner looks a little better here than it is. That does no harm: the table is made from other recordings.

## 4. The table

Both models hear the same recordings in the pipeline of the product, on the same GPU, one directly after the other in changing order. Both get the best preparation of Nano. The trained model is merged first, so it has the size and the parts of the original.

| Set | Recordings | Intervals over |
|---|---:|---|
| Commands (360 of them short) | 1,864 of 2,024 | speakers |
| Sentences | 338 | recordings |
| Books | 512 | readers |
| Telephone | 562 | recordings |
| English | 394 | recordings |
| Sounds without speech | 190 | |

- The program refuses a verdict if a single recording is missing.
- The books have only four readers, so their interval is coarse.
- A few telephone recordings are longer than the minute that the product accepts. Both models hear them completely.
- **A correction:** the criterion says "all 1,864" commands, but there are 2,024. The 1,864 are the 360 short ones and the 1,504 of [an earlier confirmation](short-commands-confirmation.md). The other 160 were in the first studies of live text. The criterion keeps exactly its 1,864; the result for all 2,024 is reported next to it.
- Also reported, but no criterion: the commands that Nano has never read, and the distance to the 2B model.
- The final test sets stay closed.
- The transcripts of the commands (CC BY-NC-SA 4.0) stay in the private output of Kaggle. The repository gets numbers only.
