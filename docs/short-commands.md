# 360 short Polish commands: which mistakes need training, and which need software?

Status: **measured on 25 December 2026, see the [result](short-commands-result.md).** Method and decision rule below are unchanged since before the run. Nothing is trained and the product is not changed.

## 1. Question

Would a fine-tuning for short Polish words pay off? A first look at 80 commands ([pull request #36](https://github.com/MuhammedCanOzkesemen/polyglotspeech/pull/36)) used whole recordings, not the rule of the product, and one person sorted 28 mistakes. This measurement uses the product and all available commands.

## 2. Measurement

**Data:** all confirmed recordings with one to three words in the Polish validation part of Speech-MASSIVE (CC BY-NC-SA 4.0, evaluation only): 360 recordings, about 100 people. The test part stays closed. These recordings are not new to the project: 80 were in the study of live text, and half of them in the study of microphones.

Each recording is transcribed four times by the same model, Cohere, on processors:

| Variant | What the model hears |
|---|---|
| **product** | the rule of the trial: under 1.5 s of speech only the speech, otherwise the whole recording |
| whole | always the whole recording, as in the study of live text |
| speech only | always only the detected speech |
| louder | the product, after the recording was brought to a fixed loudness |

"product" is the result. The other three answer one question: **can another preparation of the sound repair the mistake?** They are diagnoses, not candidates that this run could accept.

## 3. Classes

Each wrong, missing or added word of "product" gets **one** class, the first that fits:

| | Class | Rule | Remedy |
|---|---|---|---|
| 1 | data | the reference text itself is misspelled or does not fit the recording | none, not a mistake of the system |
| 2 | nothing written | the whole answer is empty | **software** |
| 3 | name | the wrong word is a name, a brand or a foreign word | **software**: a list of names in the search |
| 4 | same sound | both texts sound the same in Polish (*akcje*, *akcję*), or differ only in spaces | neither; a rule for writing or a language model |
| 5 | one sound | one sound or the ending differs, or both are forms of the same word | **training** |
| 6 | other | anything else | **training, perhaps** |

**Uncertainty is part of the result.** Each mistake that could reasonably belong to two classes gets both. The shares are then reported as a range: once with every doubt against training, once with every doubt for it. A script sorts classes 2, 4, 5 and 6 a second time by fixed rules of Polish pronunciation; its agreement with the reader is reported. Nobody listens to the recordings.

## 4. Decision, fixed now

| Share of classes 5 and 6 among all wrong words | Consequence |
|---|---|
| at least half, even with every doubt against training | training is a sensible tool; go on with the data of #36 |
| below half, even with every doubt for training | software first; training for short words is dropped |
| in between | not decided; the software remedies come first, because they cost less, and the count is repeated after them |

A variant is worth its own confirmation later if it repairs clearly more recordings than it breaks: the 95% interval of the difference in right recordings, drawn over speakers, excludes zero.
