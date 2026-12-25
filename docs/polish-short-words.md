# Short Polish words and commands: what training data are missing

Status: **research, 25 December 2026. Nothing is trained, no account was created, no data were added.**

## 1. Answer

1. **Our 20 hours of training data contain almost no commands and no single words.** They are speeches, books and encyclopaedia sentences.
2. **Free data without a new account close half of the gap.** The Multilingual Spoken Words Corpus has single words of 2,161 people, but hardly any command: of 20 usual command words, 10 do not occur at all.
3. **Real commands exist in one small open collection** (PWR, about 1 hour). It needs a click by the owner to accept its terms on Hugging Face.
4. **Data are not the first step.** Of 28 wrong words in 80 short commands, about 12 are of a kind that training could repair. The product already treats one other group without training.

## 2. What goes wrong today

80 commands of one to three words (Speech-MASSIVE validation), read by the reference model as whole recordings: 28 of 204 words wrong, 13.7%. Sorted by hand:

| Group | Wrong words | Would training on short words help? |
|---|---:|---|
| One ending or one sound is different (*włącz* / *włączę*) | 7 | **yes, probably** |
| Heard as something else | 5 | **yes, perhaps** |
| **No text at all** (4 recordings) | 7 | **no.** In 3 of them the model wrote the right words for a shorter part of the same recording, and nothing for the whole. This is the [known effect of silence](https://github.com/MuhammedCanOzkesemen/polyglotspeech/blob/feat/speech-check/docs/short-answers.md) around short speech. The product cuts short speech out; this measurement did not |
| Foreign and invented names | 7 | no, rather a list of names |
| Spelling mistake in the data itself | 2 | no, the model is right |

One of the "endings" cannot be heard at all: *akcje* and *akcję* sound the same.

**80 recordings show the kinds of mistakes, not their exact shares.** One person sorted them, which is a judgement.

## 3. What the present training data lack

| | [Selected data](polish-training-plan.md) | Needed |
|---|---|---|
| Sentences | 6,436 recordings, 20.4 h | enough |
| Length | about 11 s on average; the selection from parliament even requires three words | 1 to 3 s |
| Commands to a device | none by purpose of the sources | imperative forms, numbers, days, yes and no |
| Silence before and after | little | much: people press a button and wait |
| Microphone | studio, parliament, own computer | telephone and laptop |

## 4. Sources

| Source | Polish content | Licence | Access | Assessment |
|---|---|---|---|---|
| [Multilingual Spoken Words Corpus](https://huggingface.co/datasets/MLCommons/ml_spoken_words) | 348,846 valid clips of 1 s, 14,519 words, 2,161 speakers (training part, counted) | CC BY 4.0 | free, no account | **Use, with limits.** Many voices. Words are cut out of read sentences by a program, only words from three letters |
| PWR "very important utterances", in [BIGOS v2](https://huggingface.co/datasets/amu-cai/pl-asr-bigos-v2) | 2,703 commands to an editor, 1.04 h | [public domain](https://arxiv.org/html/2408.00005v1) according to the authors of BIGOS; the collection as a whole says CC BY-SA 4.0 | log in and accept terms: **owner** | **Best match for commands.** Few speakers, studio. The original page could not be reached, so the licence is confirmed by one source only |
| PWR "short words", same place | 939 utterances with *w, z, o, i*, 1.43 h | the same | the same | Useful: these words are missing in the corpus above |
| [MInDS-14](https://huggingface.co/datasets/PolyAI/minds14) | 562 requests to a bank by telephone, 3.1 h | CC BY 4.0 | free, no account | Good telephone sound, but only 10 of 562 have at most three words (median 15). As a test of the telephone more valuable than for training |
| [Common Voice](https://datacollective.mozillafoundation.org/datasets/cmflnuzw6srrr8hlbizqk5115) | sentences; a separate part with single words exists, Polish not confirmed | CC0 | account at Mozilla: **owner** | Not now. The first source contains its words already |
| Speech-MASSIVE | the best commands of all | CC BY-NC-SA 4.0 | free | **Never for training.** It is our measure |
| Artificial voices | any sentence | depends on the voice | | Not now. The model could learn the voice instead of the language |

### How much the words corpus covers

| Group | Words looked for | Present | Clips |
|---|---:|---:|---:|
| Numbers 0 to 10 | 11 | 11 | 1,861 |
| *tak, nie, dobrze, dalej* and similar answers | 11 | 9 | 16,132 |
| Usual commands (*włącz, otwórz, zadzwoń, usuń, pokaż* ...) | 20 | **10** | **104** |
| Days of the week | 7 | **2** | 20 |
| Words of one or two letters (*w, z, na, do*) | 15 | **0** | 0 |

With at most 20 clips of a person and 20 of a word, 29,041 clips remain: 8.1 hours, 2,115 speakers, 9,611 words. More would only repeat *nie* and a few voices (the ten most active people have 36% of all clips).

**A trap:** 2,146 of the 2,405 speakers in its validation and test part also speak in the training part. Our earlier tests of short answers used words from the validation part. For training, the speakers must be divided again, and these tests can no longer judge a model that was trained on this corpus.

## 5. Recommendation

| Step | What | Cost | Decides |
|---|---|---|---|
| 1 | Measure all 360 short commands with the **product's** rule for short speech, and sort the remaining mistakes | GitHub Actions, free | go on only if endings and wrong sounds are **at least half** of the wrong words. Otherwise training is the wrong tool |
| 2 | The owner accepts the terms of BIGOS on Hugging Face, or decides against it | no money; the collection learns the user name | whether real commands are available |
| 3 | A set of about 3 hours: 2 h of single words (capped as above), 1 h of PWR | free | checked by a script like the present selection |
| 4 | Join it as a **fourth part** to the three present sources, never alone | free T4, with approval | E1 lost on other speech because it learned one kind only |

- **Silence is part of the data.** Half of the clips get 0.5 to 3 s of quiet room on both sides. This is the situation in which the reference fails, and costs no new recording.
- **The measure stays the same:** the short commands of Speech-MASSIVE, 104 unknown people. Success would be a lower error rate there without a loss on sentences.
- **Open question about the target.** These are mistakes of Cohere, the reference. Whether Cohere can be fine-tuned on a free T4 has not been tried. For the streaming model the way is planned already.

I would not collect more before step 1.
