# Short answers: why they disappear, and what keeps them

Status: cause measured, solution built and checked with a small number of words. Written on 25 December 2026.

[C1b](voice-detection.md#5-result-of-c1b) proposed the *gate*, but it drops about a quarter of the utterances under one second. "Yes", "tak" and "evet" are the
most important words a user can say to a product, so this is treated as a defect.

Data: [results/short-answers-b40154f](../results/short-answers-b40154f), made by [scripts/short_answers_study.py](../scripts/short_answers_study.py). Words come from the
[Multilingual Spoken Words Corpus](https://huggingface.co/datasets/MLCommons/ml_spoken_words) (CC BY 4.0), short segments from AMI and EdAcc. No training.

## 1. Two causes

**The detector ignores speech under 0.25 s.** Answers and sounds that pass with other limits (equal loudness, threshold 0.5):

| Shortest speech that counts | Polish, of 364 | Turkish, of 206 | English, of 357 | AMI, of 200 | EdAcc, of 200 | Sounds without speech, of 257 |
|---|---|---|---|---|---|---|
| 0.25 s (*gate*) | 133 | 158 | 292 | 149 | 145 | 4 |
| **0.1 s** | **346** | **205** | **355** | **188** | **198** | **19** |
| 0.03 s | 361 | 206 | 357 | 190 | 200 | 38 |

A lower threshold or added silence helps less, or lets more noise through.

**Cohere writes nothing for one word in a long quiet recording.** The gate gives it the whole recording. Correct texts:

| What the model hears | English, Cohere | Polish, Cohere | Turkish, Bitig |
|---|---|---|---|
| the word alone | 29 of 30 | 32 of 40 | 25 of 30 |
| 0.3 s of a quiet room on both sides | 28 | 32 | 24 |
| 1 s | 22 | 20 | 26 |
| 5 s | **11** | **11** | 25 |
| **5 s, reduced to the detected speech** | **29** | **32** | **26** |

The empty texts have a high confidence, so nothing would warn the user.

## 2. Alternatives

| Alternative | Assessment |
|---|---|
| Shorter limit only | Finds the words, but Cohere still loses them, and Bitig writes text for more sounds |
| No detection for Cohere | Does not help: the empty texts come from the silence, not from the detector |
| Always give the model only the speech (*leveled*) | Failed in C1b: a loss on clean sentences is not ruled out |
| Decide by confidence | Fails: Bitig wrote "Evet." for 11 of 257 sounds without speech, and invented texts often have a high confidence |
| Another detector | Does not solve the second cause, and adds a model |
| **Limit of 0.1 s, cut out short speech, ask the user to check it** | **Chosen** |

## 3. The rule: `answers`

1. Speech counts from 0.1 s.
2. With less than 1.5 s of speech, including 0.3 s of padding on both sides, the model gets only the speech. Otherwise it gets the whole recording, as in C1b.
3. A short text is always marked with `short_speech`: the product shows it and asks the user to check it. It never triggers an action by itself.
4. Without speech, the product says so. Nothing is dropped silently.
5. In English and Polish, short speech that the detector is less sure of is heard twice ([silence.md](silence.md)). Added later.

Rule 3 is necessary. 19 instead of 4 of the 257 sounds now reach the model, and one Polish "nie" (no) became "Tak." (yes).

## 4. Limits

- The words were cut out of read sentences. Real answers are longer and clearer, but nobody has measured them here.
- 30 to 40 words per language show the cause, not an accuracy. Turkish "tamam" does not occur in the corpus.
- The limit of 1.5 s is a choice, not a measurement: speech between 0.6 and 1.5 s was hardly tested.
- Common Voice, the source of the words, may be part of the training data of the models.
- The combined rule has not run on the data of C1b. Sentences go through the same path as in the gate.
