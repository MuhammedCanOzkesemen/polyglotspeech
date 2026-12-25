# Two repairs for short commands: confirmation

Status: **rule and recordings, fixed before the run.** Nothing is trained. Both repairs are options of the pipeline that are off; the product of the trial does not contain them.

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
