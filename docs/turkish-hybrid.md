# Turkish hybrid: Bitig in 8 bits behind a small model

Status: measured, available as an option (`bash scripts/trial.sh tr-hybrid`), **not the default**. Written on 25 December 2026.

Reference: Bitig in 32 bits, the Turkish system of the voice trial. The hybrid runs the same model in 8 bits. A small model, seda v0.2, first
decides whether a short sound contains words. Script: [turkish_hybrid_study.py](../scripts/turkish_hybrid_study.py). Data: [results/turkish-hybrid-7d54d27](../results/turkish-hybrid-7d54d27).
No training, no final test set.

## Data that tuned none of the models

- **Phone:** 520 customer turns of [ThinkVoice-Santral](https://huggingface.co/datasets/ThinkVoiceAI/ThinkVoice-Santral) (CC BY 4.0), role-played calls over a real line, 10 speakers,
  published after the models. 65 of the turns below are marked as difficult.
- **Commands:** 360 utterances of the Turkish validation split of [Speech-MASSIVE](https://huggingface.co/datasets/FBK-MT/Speech-MASSIVE) (CC BY-NC-SA 4.0, only for this evaluation), 71 people
  with their own microphones. whisperturbo-fp was developed with other parts of this set, so its number here may be too good.
- **Sounds:** 150 coughs, breaths, keys and similar sounds that pass the voice detector and that no earlier study used.

Utterances with numbers are counted apart, because the models write them differently (digits or words).

## Accuracy

WER / CER in %. Brackets: 95% interval of the difference in WER to the reference, drawn over whole calls or speakers.

| System | Phone (346) | Commands (333) | Short answers right, of 98 |
|---|---|---|---|
| **Bitig, 32 bits (reference)** | 16.9 / 8.3 | 9.7 / 2.1 | 50 |
| Bitig, 8 bits | 16.4 / 7.5 [-1.3, 0.2] | 9.9 / 2.4 [-0.6, 1.3] | 53 |
| **Hybrid: 8 bits behind seda** | 16.4 / 7.5 [-1.3, 0.2] | 9.9 / 2.4 [-0.6, 1.3] | 53 |
| Bitig, 8 bits, behind Kulak | 16.5 / 7.7 [-1.2, 0.3] | 9.9 / 2.4 [-0.6, 1.3] | 51 |
| whisperturbo-fp, 8 bits | 17.9 / 7.9 [-0.5, 2.3] | 10.4 / 2.1 [-0.5, 2.0] | **60** |
| seda alone, *balanced* | 25.3 / 13.3 [6.4, 10.4] | 14.1 / 4.3 [2.6, 6.4] | **60** |
| seda alone, *final* | 23.6 / 12.1 [4.7, 8.8] | 12.6 / 3.1 [1.3, 4.9] | 59 |
| Kulak alone | 26.0 / 12.4 [6.7, 11.4] | 15.4 / 3.9 [4.1, 7.6] | 50 |

## Invented text, time and memory

One machine for all times (4 virtual processors, median). A codespace may be faster or slower, the ratios are what counts.

| System | Text for short sounds, of 78 | for all sounds, of 150 | Short answer | 3 to 6 s | 10 to 20 s | Peak memory |
|---|---|---|---|---|---|---|
| **Reference** | 78 | 150 | 17.4 s | 18.4 s | 22.6 s | 8.2 GB |
| **Hybrid** | **8** | 80 | 11.2 s, a rejected sound 0.1 s | 12.0 s | 14.7 s | 3.8 to 4.8 GB |
| Hybrid that asks seda for **every** recording | 8 | **16** | the same | +0.3 s | +0.7 s | the same |
| whisperturbo-fp behind seda | 8 | 80 | 10.6 s | 11.0 s | 11.6 s | 2.0 GB |
| seda alone, *balanced* | 8 | 16 | 0.1 s | 0.3 s | 0.7 s | 0.7 GB |

## What follows

1. **The hybrid is better than the reference in every measured respect except one:** seda hears nothing in 4 of 880 utterances with speech, and all 4 were
   transcribed wrongly before as well. The user is asked to repeat them.
2. **seda alone is no replacement.** It is a hundred times faster, but on the phone it makes half as many errors again. The gain on FLEURS in our earlier
   study was too optimistic, because seda was tuned on FLEURS.
3. **Asking seda for every recording** removes most of the remaining invented text (80 to 16) and costs 2 right utterances of 880. This is the better
   form of the hybrid. It is not implemented yet.
4. **11 s for a word remain too long.** Whisper always computes 30 s of audio. More speed needs a GPU or another kind of model. Turkish is the third
   priority of the project, so this waits.

## Licence, maintenance and dependencies

| | seda v0.2 | UfakZeka Kulak | sherpa-onnx 2.0.4 |
|---|---|---|---|
| Licence | CC BY-SA 4.0 | Apache 2.0 | Apache 2.0 |
| Size | 93 MB | 43 MB | 17 MB, two packages |
| Published | October 2026, last change in November | October 2026, last change in November | 2.0.4 in December, three releases in the last six weeks |
| People | one author | one author | 16,900 stars, but one person writes most of it |
| Known vulnerabilities | - | - | none in OSV |

**Licence.** CC BY-SA allows commercial use with attribution. Whoever *shares* a changed model has to
use the same licence. We download the unchanged files from the author and share none of them, so
this repository can stay under its own licence. A product that ships the files has to name the author
and the licence, and a fine-tuned or converted copy that we publish would be CC BY-SA again. Some
companies avoid share-alike licences on principle. Kulak has no such condition. (This is our reading
and no legal advice.)

**Maintenance.** One person each, and few users so far. A pinned commit protects us from changes, not
from a deleted repository: a new installation would then fail. Before a real deployment, a copy of the
files belongs into our own storage, which both licences allow. The gate is one class with one method,
so a model can be replaced without a change in the pipeline.

**Dependencies.** sherpa-onnx brings a compiled library with its own ONNX Runtime. Version 2 is two
months old. The model files are graphs and tables: loading them runs no Python code, and no custom
operators are needed. The exact versions are in `requirements/engines.txt`, without hashes, because
the lock file does not contain the optional engines. That is good enough for a trial and should change
if the hybrid becomes the default.
