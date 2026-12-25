# Names, places and dates: first look on half of the speakers

> **Measured later on the same day:** neither language meets the limit, see [entities-result.md](entities-result.md). The text below is kept as it was written before.

Status: **settings are chosen, nothing is decided.** 25 December 2026. Plan and limits: pull request [#32](https://github.com/MuhammedCanOzkesemen/polyglotspeech/pull/32).

The taggers read the **correct text**, without recognition errors, of the first half of the speakers. Labels and thresholds were chosen on the same sentences. So these numbers are **too good on purpose**: they show what is possible, not what a user gets. The second half of the speakers has not been read.

F1 for persons, places and dates together; the entry limit of the plan is 0.70, measured later on transcripts of the other speakers.

| | Polish (323 entities) | English (287 entities) |
|---|---:|---:|
| Word list from other speakers | 0.458 | 0.609 |
| HerBERT NER / BERT NER (no dates by design) | 0.357 | 0.426 |
| **GLiNER2 multi** | **0.663** | **0.746** |

| GLiNER2, F1 | Polish | English |
|---|---:|---:|
| person | 0.552 | 0.603 |
| place | 0.637 | 0.839 |
| date | 0.745 | 0.773 |
| *time* | *0.337* | *0.661* |
| *organisation* | *0.466* | *0.512* |

## Reading

- **Polish will probably miss the limit.** 0.663 is already below it without recognition errors. Only the capitals of the real transcripts could help. This is an expectation, not a result.
- **English has a chance, not more.** 0.746 leaves little room for recognition errors.
- **Persons are the weak kind in both languages.** GLiNER2 finds 82% of them in Polish, but only 42% of its finds are right. The texts have no capitals here; the transcripts of the product do. The final measurement separates this effect (versions B and C in the plan).
- In English, a plain word list is **better than the model for dates** (0.828 against 0.773). Dates are a small, closed vocabulary.
- The models for one language know no dates, and find places less well than GLiNER2. In English, BERT NER is as good for persons (0.609).

## Checked

The whole chain, from the recording to the table, ran on 20 recordings of the first half for each language. Its numbers mean nothing with so few entities and are not reported.

## Next, not started

One run on the second half: transcripts by the reference, about an hour on free GitHub machines (*estimate*), then the decision for each language by the rule of the plan. If Polish misses the limit, the result is published and nothing is connected.

Numbers: [results/entity-choice](../results/entity-choice). Licences: GLiNER2 Apache 2.0, HerBERT NER CC BY 4.0, BERT NER MIT; Speech-MASSIVE CC BY-NC-SA 4.0 and SLURP (texts CC BY 4.0, sound CC BY-NC 4.0) for evaluation only.
