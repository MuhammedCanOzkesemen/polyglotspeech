# Criteria for version 0.1.0

Fixed on 28 December 2026, **before any of the data below existed or was opened**. They are not changed afterwards.

**What 0.1.0 claims:** it writes down speech in Polish, English and Turkish, in a browser, in recordings of at most 60 seconds.

The first gate was the [trial in Polish](polish-trial.md). It was missed twice, on single words and on one of four sentences, and stays recorded as missed
([both trials](short-words.md#10-the-second-trial)). These criteria do not replace that result. They belong to a narrower claim: speech in sentences, not single words.

## The criteria

| | Measured on | Limit |
|---|---|---|
| **K1** Final accuracy | FLEURS test, once: 758 recordings in Polish, 647 in English, 743 in Turkish | in each language, not more wrong words than Whisper large-v3 on the same recordings |
| **K2** Everyday sentences, real microphones | 10 fixed sentences in each language, on an iPhone and on a laptop | **WER of at most 10% in each of the six combinations** |
| **K3** Nothing lost, nothing invented | the same sessions, and 3 silent recordings of 10 s on each device | no recording and no text is lost; no text for silence |
| **K4** Security and checks | [security review](security-review.md) and GitHub | no known open finding without a written reason; all checks of the release commit pass |
| **K5** Honesty | README, demo and release notes | the limit with single words and both missed trials are stated |

The product is released only if all five are met. If one is missed, the result is published, and the owner decides about a smaller claim, for example without one language. A missed combination is never averaged with a good one.

## State

| | |
|---|---|
| **K1** | **Met** on 29 December 2026 in all three languages: 406 instead of 651 wrong words in Polish, 531 instead of 673 in English, 587 instead of 702 in Turkish ([run](../results/final-test-da5dfc805eea), [table](../README.md#results)) |
| **K2, K3** | Not measured. Postponed by the owner on 29 December 2026 |

Until then there is no version 0.1.0, only the public preview.

## How K1 is counted

- **Three systems, the same recordings, one GPU:** the product, large-v3, and Whisper-small, which was our first baseline.
- The product is what a user gets: speech detection in the mode *answers*, Cohere Transcribe 2 in Polish and English, Bitig in Turkish.
- The [normaliser](../src/polyglotspeech/text/normalize.py) in version 2, all recordings, no repeats. The 95% interval of the difference is published, but the limit is the number itself.
- **Whatever comes out is published.** No setting is changed and measured again on this data.
- The test split of the audiobooks (MLS) stays closed. It is not needed for K1 and is the only unseen Polish test for a later version.

## How K2 and K3 are counted

- Sentences, order and counting are in the [form](../tools/device-trial.html). It works without the internet, counts in the browser and stores nothing.
- Polish is read by a native speaker. English and Turkish are read by the owner, who is no native speaker of English. That is said next to the result.
- **Every sentence counts at its first attempt.** It is repeated only if it was misread or somebody interrupted. That is decided *before* the text is read, and the number of repeats is written down.
- WER uses the rules of the normaliser: capitals and punctuation do not count. The sentences have no numbers, so that "10" for "ten" is no question.
- The laptop is used with the sound effects of Windows as they are for its owner. Their state is written down.
- Only counts leave the form. Neither sound nor text of a speaker is stored.

**What ten sentences can show:** 87 words in Polish, 101 in English and 75 in Turkish for each device, so one wrong word is 1.0 to 1.3 points. A system that gets 5% of the words wrong passes one combination almost always, one with 8% in about four of five
cases, if mistakes were independent. K2 finds a clearly broken combination. It is no precise measurement; that is K1.
