# Names, places and dates: result

Status: **measured once, on 25 December 2026, on speakers who were not used to choose anything. Neither Polish nor English meets the limit.** The tagger is not part of the product.

Plan and rule, fixed before: [#32](https://github.com/MuhammedCanOzkesemen/polyglotspeech/pull/32), section 6. How the settings were chosen: [entities-first-look.md](entities-first-look.md). Commit `dc708e6`, free GitHub machines, [numbers](../results/entity-result-dc708e6) without texts.

## 1. Decision for each language

F1 for persons, places and dates together, on the transcripts as the product writes them. An entity counts only with the right kind and exactly the right words.

| | Polish | English |
|---|---:|---:|
| Sentences / entities | 1,046 / 354 | 986 / 331 |
| **GLiNER2, F1 (95% over speakers)** | **0.622** (0.583 to 0.657) | **0.662** (0.612 to 0.706) |
| Limit 0.70 | **not met** | **not met** |
| Word list from other speakers | 0.542 | 0.583 |
| Advantage over the word list | 0.028 to 0.132, met | 0.021 to 0.134, met |
| Model for one language (HerBERT / BERT), knows no dates | 0.195 | 0.417 |
| **By the rule** | **connect nothing** | **connect nothing** |

In Polish even the upper end of the interval is below 0.70. In English it is above, so more data could change the answer, but the rule asks for the value itself.

## 2. Each kind for itself

GLiNER2 on the transcripts as written:

| | Polish: marks | Precision | Recall | F1 | English: marks | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Person | 77 | 0.52 | 0.82 | 0.633 | 65 | **0.38** | 0.66 | 0.483 |
| Place (cities, streets, countries) | 94 | 0.51 | 0.69 | 0.586 | 113 | 0.76 | 0.68 | 0.720 |
| Date | 183 | 0.66 | 0.62 | 0.639 | 153 | 0.76 | 0.70 | 0.728 |
| Organisation, not in the decision | 22 | 0.38 | 0.50 | 0.431 | 31 | 0.52 | 0.52 | 0.516 |
| *Time, not in the decision* | *74* | *0.49* | *0.28* | *0.359* | *61* | *0.15* | *0.12* | *0.131* |

- Organisations are too few for a conclusion.
- English places and dates are above 0.70 when they are taken alone. That was seen **afterwards** and is not a decision; it would need its own rule and new recordings.
- For English dates a plain word list is better than the model: 0.815 against 0.728.

## 3. Where it is lost

| F1 of GLiNER2 | Polish | English |
|---|---:|---:|
| A: correct text of people, small letters | 0.673 | 0.756 |
| B: transcript in the same form | 0.644 | 0.682 |
| C: transcript as written, with capitals and punctuation | **0.622** | **0.662** |
| Found on A and lost on B by recognition errors | 15 of 262 (6%) | 36 of 256 (14%) |
| C, if a part of the right words is enough | 0.787 | 0.752 |

1. **In Polish the tagger is the limit, not the recognition.** It misses 0.70 on the correct text already.
2. **In English recognition errors cost the difference.** On the correct text it reaches 0.756.
3. **Capitals did not help**, against the expectation in the first look. Both languages lose about 0.02.
4. In Polish many marks have the right place but not the exact words: 0.787 instead of 0.622 with the softer count. The rule asks for the exact words.
5. The plan starts work on a search that prefers given names if a quarter of the entities is lost by recognition errors. **6% and 14% are below that**, so it does not start.
6. English persons are clearly below dates on B (0.550 against 0.736). By the plan, names get their own number when a fine-tuned model is evaluated.

Time: 0.10 s and 0.13 s for a sentence on a processor.

## 4. Consequence

- The tagger stays off. An integration for trials exists only as an option that marks its results as an experiment (#41).
- It is not tuned further on these sentences: both halves have been read now. Another attempt needs other data or another model.

Data: Speech-MASSIVE (CC BY-NC-SA 4.0) and SLURP (texts CC BY 4.0, sound CC BY-NC 4.0), for evaluation only. Commands to an assistant, read aloud; other texts can differ.
