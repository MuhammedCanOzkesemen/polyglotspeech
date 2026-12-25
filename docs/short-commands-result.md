# 360 short Polish commands: result

Measured on 25 December 2026 on GitHub Actions, commit `58ef316`. No training, no test split. The product is not changed. Method, classes and rule were fixed before: [short-commands.md](short-commands.md). [Numbers and classes](../results/short-commands-58ef316), without texts.

> **Later on the same day:** the two repairs of section 3 were [measured on 1,859 other recordings](short-commands-confirmation.md) and **not confirmed**. The text below is kept as it was written before.

## 1. Answer

1. **The product writes 281 of 360 commands exactly right (78%).** 112 of 901 words are wrong: 12.4% (95%: 9.6 to 15.5).
2. **Decision by the rule: not decided, so software comes first.** 49 to 60 of the 112 wrong words (44% to 54%) are of a kind that training could repair. The limit of one half lies inside this range.
3. **Two small changes of the software look useful** and cost no training: a fixed loudness, and a second attempt with the speech alone when the answer is empty.
4. **Training keeps a real target:** about 55 wrong words, 6 of the 12.4 points.

## 2. What kind of mistakes?

| Class | Wrong words | Without doubt | Remedy |
|---|---:|---:|---|
| The reference text is misspelled | 17 | 12 | none. In 12 of them the system wrote the right word |
| Nothing written (5 commands) | 12 | 12 | **software** |
| Names, brands, foreign words | 15 | 7 | **software**: names given to the search |
| Same sound, other spelling or spaces | 13 | 13 | neither; 8 of them are *e-mail* against *email* and *x y* against *xy* |
| One sound or the ending | 26 | 19 | **training** |
| Something else was heard | 29 | 18 | **training, perhaps** |
| **All** | **112** | 81 | |

- **30 of the 112 say little about the system**: misspelled references and other spellings of the same sound. Among the remaining 82, training could address about two thirds. This is an observation after the run and does not change the decision.
- **In 24 of the 40 commands with such a mistake, the command word itself is wrong** (*włącz, graj, usuń, odtwórz*). It is a small vocabulary. A list of expected words in the search could help here too, which is not measured, and would only fit a product for commands.
- Seven wrong commands contain the wake word *olly*, which is not Polish. In four of them it is the only mistake.
- Quiet recordings are hardly worse: 25% of 36 have a mistake, against 22% of the others.

## 3. What can software repair? Measured

| What the model hears | Right, of 360 | Repaired | Broken | Wrong words | Empty |
|---|---:|---:|---:|---:|---:|
| **Product** | 281 | | | 112 | 5 |
| Whole recording | 279 | 2 | 4 | 112 | 9 |
| Speech only, always | 286 | 12 | 7 | 109 | 0 |
| **Product at a fixed loudness** | 286 | **5** | **0** | 104 | 6 |

- **Fixed loudness** meets the condition for a confirmation: +0.3 to +2.7 points of right commands. It is the best of three variants on 360 recordings, and five cases are few. It also emptied one very quiet recording.
- **Speech only for everything** is not demonstrated (-1.1 to +3.7) and breaks seven commands.
- **A second attempt only when the answer is empty** was calculated after the run from the same texts: 284 right, 107 wrong words. It repairs three of the five empty answers exactly and one up to a space. The fifth, a very quiet one, became an invented sentence. The page would therefore have to mark such a text.
- Both together: 289 right (80%), 98 wrong words (10.9%). **This combination was found on these recordings and needs a confirmation on others.**

The five empty answers have 1.6 to 2.3 s of speech in 3.3 to 6.2 s of recording: just above the limit of 1.5 s under which the product cuts out the speech. This limit was a choice and not a measurement.

## 4. How certain is the sorting?

| Source of doubt | Size |
|---|---|
| Mistakes with two reasonable classes | 31 of 112 words; that is why the share of training is a range |
| Chance of the sample | best estimate 49%, 95% interval over speakers about 37 to 61 |
| Second sorting by fixed rules of pronunciation | same class in 45 of 50 comparable places; same side, training or not, in 47 |
| One correction after this comparison | *zaparz* and *zapasz* sound the same. The rule was right and the reader wrong; one word moved from "one sound" to "same sound" |
| **One reader, who is a language model and did not listen** | the largest doubt. A slip of the speaker counts as a mistake of the system here |

Names and misspelled references were decided by the reader alone. A second reader should sort the 79 wrong commands without seeing these classes.

## 5. What would training have to show?

- **Possible gain:** if training repaired a quarter of the 55 words and broke nothing, the errors would fall from 12.4% to about 10.9%. This is arithmetic, not a forecast.
- **It would be visible:** a net change of five commands was just outside chance in this measurement.
- **It has to come on top of the software.** The comparison is the product with its repairs, not the product of today.
- **These commands may not be used to choose training words.** We know their mistakes now. The words have to come from general lists.

## 6. Limits

Read commands by 103 people, not spontaneous speech. 80 of the recordings were in an earlier study, and others helped to test the detection of short speech. Processors in FP32; the GPU uses FP16, which changed almost nothing before.
