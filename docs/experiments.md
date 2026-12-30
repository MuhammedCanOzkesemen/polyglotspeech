# What was tried

Every experiment of the project with its question, its number and what followed. Limits were fixed before a run, and results that missed them are here as well.
WER is the share of wrong words. Unless something else is written, the data is FLEURS validation.

## The final test

FLEURS test set, used once on 29 December 2026, after everything was fixed ([criteria](acceptance-v0.1.0.md), [run](../results/final-test-da5dfc805eea)):

| | Product | Whisper large-v3 | Difference in points, 95% interval |
|---|---:|---:|---|
| Polish | 2.83% | 4.53% | -1.71 (-2.16 to -1.26) |
| English | 3.67% | 4.66% | -0.98 (-1.31 to -0.67) |
| Turkish | 4.55% | 5.44% | -0.89 (-1.38 to -0.43) |

The limit was met in each language. In Polish and Turkish the lead is smaller than on validation (2.36 and 1.39 points), in English larger (0.70).

## In the product

| Question | Result | Followed by |
|---|---|---|
| Which model for Polish and English? | Cohere Transcribe 2: 2.76% WER in Polish against 5.12% for Whisper large-v3, and 4.08% against 4.79% in English ([comparison](cohere-comparison-plan.md#8-result)) | in use |
| Which model and engine for Turkish? | Bitig Large 1.0: 5.90% against 7.29% for large-v3; 14.69% against 17.75% on media recordings ([engines](engine-comparison.md)) | in use |
| How does silence stay without text? | Without a detector, Bitig wrote a text for all 257 recordings of noise and silence ([detection](voice-detection.md)) | Silero decides before the model |
| Why was "tak" lost? | the detector refused short answers in quiet rooms ([short answers](short-answers.md)) | repaired |
| Does cutting pauses help? | it cost up to 2.6 points in difficult English ([detection](voice-detection.md)) | nothing is cut from sentences |

## Tried and rejected

| Question | Result | Reason |
|---|---|---|
| Whisper-small, fine-tuned on 9 hours of Polish | audiobooks **worse** by 2.61 points (1.77 to 3.52) ([analysis](evaluation-results.md)) | it learned the style of one kind of data |
| Fine-tuning Nano (0.45B) for short Polish commands, [#44](https://github.com/MuhammedCanOzkesemen/polyglotspeech/pull/44) | 8.0% fewer wrong words instead of 10%, but 23% fewer in short commands. **Three of eight criteria missed** | text for 44 instead of 24 of 190 sounds, and four new loops |
| Louder sound and a second attempt for short commands, [#39](https://github.com/MuhammedCanOzkesemen/polyglotspeech/pull/39) | 17 of 1,859 recordings repaired, 11 broken | no clear gain, more invented text |
| A second listening against invented words ([silence](silence.md)) | right Polish answers in a telephone band fell from 65 to 29 | too expensive |
| Names, places and dates in the text, [#35](https://github.com/MuhammedCanOzkesemen/polyglotspeech/pull/35), [#41](https://github.com/MuhammedCanOzkesemen/polyglotspeech/pull/41) | F1 0.622 in Polish and 0.662 in English, limit 0.70 | below the limit in both |
| A C++ ring buffer for live sound, [#30](https://github.com/MuhammedCanOzkesemen/polyglotspeech/pull/30) | twice as fast as Python: 1.5 instead of 2.9 µs | one block arrives every 2,667 µs, so nobody notices |
| Live text from a streaming model, [#29](https://github.com/MuhammedCanOzkesemen/polyglotspeech/pull/29) | 21.7% WER in Polish against 4.4% for the product | too many wrong words |

## Works, but not in 0.1.0

| | Result | Why later |
|---|---|---|
| Live text in Polish from the product's own model, [#34](https://github.com/MuhammedCanOzkesemen/polyglotspeech/pull/34), [#42](https://github.com/MuhammedCanOzkesemen/polyglotspeech/pull/42) | confirmed on 400 new recordings: first text after 1.86 s, 5.7% wrong words in the preview | needs a GPU for one user, and its page has to be written again |
| Faster Turkish without a GPU, [#25](https://github.com/MuhammedCanOzkesemen/polyglotspeech/pull/25), [#26](https://github.com/MuhammedCanOzkesemen/polyglotspeech/pull/26) | one word in 11.2 instead of 17.4 s; text for 8 instead of 78 of 78 short sounds | four of 880 recordings lose their text; lowest priority |

## Trials with people

| | Result |
|---|---|
| Polish, native speaker, 27 and 28 December 2026 | **missed twice.** Single words: 21 of 40 right, both times. Sentences: first and last word in three of four. Commands: 8 of 8 on both microphones ([both trials](short-words.md#10-the-second-trial)) |
| Polish, English and Turkish sentences on an iPhone and a laptop | not done yet ([criteria](acceptance-v0.1.0.md)) |

## Preparations

Plans and studies of data that led to the experiments above: [#28](https://github.com/MuhammedCanOzkesemen/polyglotspeech/pull/28) phase 2, [#31](https://github.com/MuhammedCanOzkesemen/polyglotspeech/pull/31) data by speaker,
[#32](https://github.com/MuhammedCanOzkesemen/polyglotspeech/pull/32) entities, [#33](https://github.com/MuhammedCanOzkesemen/polyglotspeech/pull/33) live text, [#36](https://github.com/MuhammedCanOzkesemen/polyglotspeech/pull/36) short words, [#43](https://github.com/MuhammedCanOzkesemen/polyglotspeech/pull/43) which model to train.

The code and full reports of the pull requests are on their branches. They are not in `main`, because the product does not use them.
