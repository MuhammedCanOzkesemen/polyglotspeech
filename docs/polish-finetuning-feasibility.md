# Polish fine-tuning: is it feasible, and which way?

26 December 2026. **Nothing was trained.** Measured on free GitHub machines, commit `0e13bff`, public training and validation data, no test split. [Numbers](../results/finetuning-feasibility-0e13bff), without texts. The product is not changed.

**Afterwards:** the training was done on 27 December 2026 and missed criteria 1, 7 and 8 ([result](nano-training-result.md)). This document, with its criteria, is unchanged.

## 1. Answer

1. **Feasible on a free Kaggle T4, by the numbers.** The small model needs about 3 GB during training, the large one 7 to 8 GB, of 16 GB. This is calculated from the architecture; a trial on the GPU has to confirm it.
2. **Do not train the reference first.** Cohere Transcribe 2 (2B) is the best open model for Polish that we found. At most about half of its mistakes in short commands can be repaired by training, and we have almost no real command recordings to do it.
3. **Train its small brother: Cohere Transcribe 2 Nano (0.45B), taught by the 2B model.** It is 3.5 times as fast and makes 1.4 times as many mistakes. This gap is large enough to measure a success.
4. **What it would bring:** a Polish model for computers without a GPU, for example for the live text, which needs a GPU today. **It would not improve the final Polish text of the product.** The 2B model stays the reference.
5. **Half of the gap closed without any training.** Nano often wrote nothing. With only the speech and a fixed loudness its errors fall from 16.2% to 12.4%. Training has to beat this better start.
6. **My estimate: a success is possible but not probable, perhaps 40%.** This is a judgement, not a measurement. The reasons are in section 8.

## 2. Which model? The rule was fixed before the measurement

| Nano is a sensible target if both hold | Measured on 600 commands | |
|---|---|---|
| it makes at least 1.3 times as many mistakes as the 2B model, and the 95% interval over speakers excludes zero | 16.2% against 8.6%: 1.9 times, +5.2 to +10.4 points | holds |
| its median time is at most 0.4 of the time of the 2B model | 0.46 s against 1.59 s: 0.29 | holds |

**Second rule, also fixed before its measurement:** the start for training is the best untrained preparation of Nano. If that one no longer makes 1.3 times as many mistakes, or the interval includes zero, training is not worth it.

| Word errors, % | 2B | Nano | Nano writes nothing (of 600) |
|---|---:|---:|---:|
| Rule of the product | 8.63 | 16.21 | 35 |
| Only the speech | 8.31 | 12.74 | 2 |
| Fixed loudness | 8.43 | 17.77 | 53 |
| **Both** | 8.43 | **12.38** | 1 |

**The rule still holds:** 12.38% is 1.43 times 8.63%, +2.3 to +5.4 points. "Both" is the best of four on the same recordings, so its true value is probably a little worse. For the 2B model no preparation is clearly better; the product keeps its rule.

On 360 commands of one to three words the best Nano has 16.8% and the 2B model 12.4%. Both models read all 840 recordings twice, on different machines: all 1,680 texts were the same.

### Other models

| Model | Polish, FLEURS word errors | Licence | LoRA | Decision |
|---|---:|---|---|---|
| [Cohere Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) (2.15B) | 2.7% | Apache 2.0 | [official loss](https://huggingface.co/docs/transformers/en/model_doc/cohere_asr_v2); done by others on 16 GB | **teacher**; later perhaps a target |
| [Cohere Transcribe 2 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) (0.46B) | 5.4% | Apache 2.0 | same code; [done for Polish](https://huggingface.co/dp997/cohere-transcribe-2.0-nano-numerals) | **target** |
| Whisper large v3 | 4.5% | Apache 2.0 | yes | worse than the reference |
| [Qwen3-ASR 1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) | 12.0% | Apache 2.0 | yes | much worse |
| [Parakeet TDT 0.6B v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) | not compared | CC BY 4.0 | NVIDIA NeMo | another toolkit, no teacher of the same family |
| Nemotron 3.5 streaming | postponed | OpenMDW 1.1 | NVIDIA NeMo | [measured before](https://github.com/MuhammedCanOzkesemen/polyglotspeech/pull/29); the live text now uses Cohere |

The numbers for FLEURS are published by Cohere, not measured by us. Cohere is therefore not a neutral source for the comparison with others.

## 3. Why did our first LoRA fail, and what is different now?

E1 made Whisper small better on its own kind of speech and **worse on books: 14.65% to 17.25%**.

| Cause ([diagnosis](e1-diagnosis-plan.md)) | Now |
|---|---|
| Too strong: already worse after 50 steps, learning rate 3e-4 | 5e-5, and strength 0.5 is compared with 1.0 |
| One kind of speech only (encyclopaedia sentences) | four kinds, none above half |
| Labels in a foreign style; a new habit with quotation marks caused loops | labels are written by the 2B model, in the style of the same family |
| Checkpoint chosen on the same kind of data | chosen on people and videos that are not in training |
| No limits for damage before the run | section 6 |

**Warnings from others.** A [Nano trained on artificial short clips](https://github.com/JessicaGarson/transcribe2-jargon) learned its words and went from 3.7% to 19% errors on normal speech. Real speech with labels of the original model, above all short speech, brought it back to 7.8%, but 4 of 73 real clips stayed empty. Silence around short clips did not help. So: real speech first, never artificial clips alone, and an own limit for empty texts.

## 4. Does it fit on a free T4?

[Kaggle](https://www.kaggle.com/docs/notebooks) gives about 30 GPU hours a week, sessions of up to 12 hours, two T4 with 16 GB each, and 20 GB of saved disk. No payment.

| Memory in GB, 8 recordings of 3 s, rank 16 | Trained numbers | Weights | Adapter and optimiser | Kept for learning |
|---|---:|---:|---:|---:|
| Nano, encoder and decoder | 11.2 million | 0.9 (1.8 in 32 bit) | 0.2 | 0.9 |
| 2B, decoder only | 3.5 million | 4.3 | 0.1 | 0.2 |
| 2B, encoder and decoder | 35.0 million | 4.3 | 0.6 | 2.8 |

- **Nano can keep its weights in 32 bit.** The T4 does not support the 16-bit format of these models (BF16) in hardware. With Nano this known risk disappears; with the 2B model it stays.
- The table is a lower limit. Memory for calculation and fragments comes on top.
- [A test in CI](../tests/test_finetuning_feasibility.py) shows on tiny models: only the adapter learns, the statistics of the normalisation stay as they are, and a merged adapter gives the same result.

| Work | GPU hours | Basis |
|---|---:|---|
| Trial of memory and speed | 0.5 | |
| Labels of 35 hours of speech by the 2B model | 4 to 5 | our time per recording on a T4 |
| One training, 2 passes | 1 to 3 | **estimate** from a [2B training on a faster card](https://huggingface.co/LzByte/cohere-transcribe-2.0-ca-v2); the trial replaces it |
| Choice among 8 candidates | 1 | estimate |
| **First result** | **7 to 10** | of about 30 a week |
| Second run with another seed | 2 to 4 | same week |

The final comparison runs on GitHub without a GPU.

## 5. Data

| Source | Polish | Licence | Access | Use |
|---|---|---|---|---|
| [YODAS-Granary](https://huggingface.co/datasets/espnet/yodas-granary), short videos | 21.1 h, 4,324 videos; **14.9 h after our filter, 15,086 recordings of one to three words** | CC BY 3.0 | free | **yes, new.** Real, short, many voices |
| VoxPopuli, MLS, FLEURS ([selection](https://github.com/MuhammedCanOzkesemen/polyglotspeech/pull/31)) | 20.4 h | CC0, CC BY 4.0 | free | **yes**, long sentences |
| English of FLEURS and VoxPopuli | about 4 h | CC BY 4.0, CC0 | free | **yes**, protects English |
| PWR commands in [BIGOS v2](https://huggingface.co/datasets/amu-cai/pl-asr-bigos-v2) | about 1 h of real commands, few people | CC BY-SA 4.0 for the collection | terms on Hugging Face: **owner** | second step |
| [Common Voice](https://datacollective.mozillafoundation.org/) | 191 h, 3,453 people | CC0 | account at Mozilla: **owner** | second step |
| [MASSIVE](https://huggingface.co/datasets/AmazonScience/massive) texts with the artificial voices of [VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) | 10,761 texts to an assistant, 1,714 of up to three words | CC BY 4.0, Apache 2.0 | free | only as a second step, at most a tenth |
| [Spoken Words](https://huggingface.co/datasets/MLCommons/ml_spoken_words) | 8.1 h of single words | CC BY 4.0 | free | no: cut out of sentences, and our tests of short answers use it |
| Speech-MASSIVE | the best commands | CC BY-NC-SA 4.0 | free | **never for training**, only the measure |

**The gap in the data stays.** The videos are short everyday speech, no commands: *włącz*, *usuń*, *ustaw* and *odtwórz* do not occur once in 28,678 recordings. We found no free, open and large collection of real Polish commands. Whether everyday speech is enough is exactly what the first run would show.

**Labels.** The texts of the videos were written by a machine and are partly wrong: the 2B model differs from them in 20.5% of the words. They are replaced by those of the 2B model. A recording is left out if both texts differ in more than half of the words.

**Privacy and licence.** The videos contain voices of real people. We store no sound and no texts in the repository, publish no list of videos, and name the sources. Before weights are published, the licences are checked again.

## 6. Success criteria, fixed before any training

**Everything is compared with the untrained Nano** in its best preparation, on the same recordings and the same machine. Intervals: 95%, drawn over speakers where they are known, otherwise over recordings.

| | Measure | Data (never used for training or choice) | Limit |
|---|---|---|---|
| **1** | **Polish commands** | **Speech-MASSIVE validation, all 1,864** | **at least 10% fewer wrong words, and the interval excludes zero** |
| 2 | Commands of one to three words | its 360 short ones | not more wrong words |
| 3 | Nothing written | the same 360 | at most 2 more |
| 4 | Polish sentences | FLEURS validation; books (MLS dev) | each: at most +0.3 points, interval below +1.0 |
| 5 | Telephone | MInDS-14 Polish, 562 | at most +0.5 points, interval below +1.5 |
| 6 | English | FLEURS validation | at most +0.3 points, interval below +1.0 |
| 7 | Invented text | our 190 sounds without speech | at most 2 more |
| 8 | Loops, speed, memory | all of the above | no new loop; at most 5% slower or larger |

- **Success:** all eight hold in the first run, and number 1 also holds in a second run with another seed.
- **Number 1 fails: stop**, and publish the negative result. Number 1 holds and another fails: one change, named before the second run, then the decision.
- **The limits are not changed afterwards.** The final test sets stay closed until success and your approval.
- **Can 10% be measured?** Simulated with our 600 commands: if training closes half of the gap to the 2B model, the criterion is met almost surely with all 1,864 commands. If it closes only a third, in about one case of eight. So 10% in practice means **half of the gap**.
- The distance to the 2B model is reported, but Nano does not replace it in any case.

## 7. Plan

| Step | What | Stop if |
|---|---|---|
| 0 | Trial on a T4, 30 minutes: memory, speed, learn 8 recordings by heart, merge | above 13 GB, a loss that is not a number, or a merged model that differs |
| 1 | Write labels with the 2B model. Set 20 parliament speakers and 200 videos aside for the choice | more than a third of the videos is left out |
| 2 | One training. LoRA of rank 16 on encoder and decoder, learning rate 5e-5, 2 passes. Every recording gets the preparation of use: only the speech, fixed loudness | |
| 3 | Choose among 4 checkpoints and strengths 0.5 and 1.0, only on the data set aside | no candidate is better than the start |
| 4 | The table of section 6, once | number 1 fails |
| 5 | Second seed; only then a proposal for the product | |

**The mixture of step 2:** short videos 40%, parliament, books and sentences together 50%, English 10%.

**Improving the 2B model itself** is a later question. It needs real commands (PWR or Common Voice) and a success with Nano, which would show that the recipe works.

## 8. What speaks against it

- **The only Polish example is modest.** The training of Nano for numbers named in section 2 improved Polish from 6.27% to 5.99% with a clean choice, a small part of the way to its teacher. It trained the decoder only and had no short speech.
- **A student rarely becomes better than its teacher**, and the teacher also makes mistakes in commands (8.4%).
- **No commands in the training data**, see section 5.
- **On the videos both models are almost equal** (20.5% and 22.6% against the machine-made texts). Perhaps they teach less than their number suggests.
- **Nobody has published this training on a T4.** Step 0 answers that for half an hour of GPU time.

## 9. Decisions of the owner

1. Approve step 0. It trains nothing that is kept.
2. Later and optional: accept the terms of BIGOS v2 on Hugging Face, or open an account for Common Voice. The first run needs neither.
