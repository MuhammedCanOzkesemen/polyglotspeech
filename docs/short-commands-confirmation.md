# Two repairs for short commands: confirmation

Status: **measured on 25 December 2026: neither repair is confirmed, and both were removed again.** Sections 1 to 3 are unchanged since before the run; the result is section 4. The options and the script existed only in commit `9c9a8eb`.

## 1. Question

On 360 short commands, two repairs [looked useful](short-commands-result.md). One was the best of three, the other was calculated afterwards. Do they hold on recordings that took no part in this, and what do they cost?

| Name | What it does | Setting |
|---|---|---|
| **loudness** | the model hears every recording at -20 dBFS, as the detector does already | `model_level_dbfs` |
| **retry** | if the model writes nothing for a recording with speech, it hears the speech alone once. The text gets the note `second_attempt` | `retry_empty` |
| **both** | together | |

## 2. Recordings

| Set | Number | Source | New in it |
|---|---:|---|---|
| **commands** | about 1,460 | Speech-MASSIVE, validation: all with four or more words that no study used | recordings; the 104 speakers are the same |
| **more commands** | 115 | Speech-MASSIVE, the small file `train_115`, never opened before. Nothing is trained with it | recordings |
| **single words** | 240 | Multilingual Spoken Words, `dev`: at most two of a word, without the four words of earlier studies; in a simulated room, half as headset and half as laptop | words and recordings |
| sounds without words | 150 | VocalSound, people of its `test` part (none of our final test sets): recordings no study used; the same rooms | recordings |
| empty rooms | 40 | recorded room noise, -60 and -50 dBFS | places in the noise |
| read sentences | 80 | FLEURS, validation | nothing; a check for damage |

The first three sets decide about benefit. Speech-MASSIVE is CC BY-NC-SA 4.0: evaluation only, and no transcript is added to the repository.

**What it cannot show:** short commands of people are used up. Of the three deciding sets, only 19 or more recordings of `train_115` and the single words are short.

## 3. Rule, for each repair alone and for both

**Confirmed** if everything holds:

1. **Benefit:** more recordings of the three deciding sets are exactly right, and the 95% interval of the difference, drawn over speakers, is above zero.
2. **No damage in a set:** in none of the three is the lower end of this interval below -1 point.
3. **No new invented text:** among the 190 sounds and rooms, at most two more have a text than with the reference.
4. **Sentences:** the word error rate is at most 0.3 points higher.
5. **Time:** the median time of a recording is at most 5% longer.
6. **Retry only:** among the texts that a second attempt adds for speech, at least half are exactly right.

If only the benefit is missing, the result is **harmless, not shown**. Anything else is **rejected**. Reported as well: right answers that were lost, wrong words, empty answers, the slowest 5%.

A confirmed repair is proposed to the owner as an option for Polish. It is not switched on by this run.

## 4. Result

Commit `9c9a8eb`, twelve free GitHub machines, processors. [Numbers](../results/short-commands-confirmation-9c9a8eb/summary.json), without texts.

| 1,859 recordings with speech | Exactly right | Repaired | Broken | Difference in points (95%) | Wrong words | Empty although speech was heard |
|---|---:|---:|---:|---|---:|---:|
| **Reference** | 1,317 | | | | 867 (8.10%) | 11 |
| Loudness | 1,323 | 17 | 11 | -0.2 to +0.9 | 854 (7.98%) | 7 |
| Retry | 1,317 | 0 | 0 | 0 | 864 (8.07%) | 10 |
| Both | 1,323 | 17 | 11 | -0.2 to +0.9 | 851 (7.95%) | 6 |

| Other limits | Reference | Loudness | Retry | Both |
|---|---:|---:|---:|---:|
| Text for 150 sounds without words, at most 2 more | 11 | **16** | 13 | **24** |
| Text for 40 empty rooms | 0 | 0 | 0 | 0 |
| 80 read sentences, WER, at most 0.3 points more | 2.65% | 2.79% | 2.65% | 2.79% |
| Median time of a recording | 1.79 s | 1.80 s | 1.79 s | 1.80 s |
| Slowest 5% of the sounds | 3.2 s | 3.2 s | **4.7 s** | **4.6 s** |

**By the rule, all three are rejected.**

- **Loudness:** the benefit is not shown, and the text for sounds grows by five where two were allowed. On the 360 commands it had repaired five and broken none. That was the best of three attempts, and a part of it was chance.
- **Retry:** it changed one of 1,859 recordings with speech, and that text was wrong. It gave text to two more coughs or similar sounds. An empty answer with speech is rare in longer commands.
- **Both:** louder sounds and a second attempt reinforce each other: more than twice as many sounds become text.

**What it means**

1. The reference stays as it is. Nothing of this is in the product.
2. The measurement also gives a better picture of the reference: **6.5% wrong words in 1,504 commands of four or more words**, against 12.4% in the 360 shorter ones. Single rare words in a simulated room are the weakest case: 95 of 240 right.
3. The count of mistakes in [short-commands-result.md](short-commands-result.md) does not change: 44% to 54% could be repaired by training, which is "not decided". Of the remedies in software, only a list of expected names is left, and it is not measured.
