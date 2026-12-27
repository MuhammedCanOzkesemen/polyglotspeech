# Single Polish words at a normal loudness

Status: **plan, written on 27 December 2026 before the first measurement.** No training, no final test set. The model, the reference and the branch of the trial stay as they are.

## 1. What happened

In the trial with a native speaker ([limits](polish-trial.md)), two limits were missed on both microphones. Nothing is merged.

| | Headset | Laptop | Limit |
|---|---:|---:|---:|
| Right words of 20 | 10 | 11 | 13 |
| of them nothing written | 4 | 3 | counted only |
| First and last word of a sentence, of 4 | 3 | 3 | 4 |

All other limits were met: 8 of 8 commands, no text for five sounds, no wrong word without a note, English 8 of 10. The speaker saw that some words appear only when they are spoken louder.
The sentence that failed is the tongue twister *W Szczebrzeszynie chrząszcz brzmi w trzcinie.*

## 2. What is already known

- **The detector heard the empty words.** In the pictures of the trial, two of them have the note "Very short". It means that speech was found and cut out, and that the model wrote nothing for it.
- **The volume alone cannot be the cause in the model.** Its feature extractor subtracts the mean of every frequency band and divides by its deviation. A recording that is amplified as a whole looks
  the same to it. This also explains why [equal loudness](https://github.com/MuhammedCanOzkesemen/polyglotspeech/pull/39) brought so little. A person who speaks louder changes something else: the distance to the noise of the room.

## 3. First run: the cause

**Recordings:** 122 single words of 26 people from [Lingua Libre](https://lingualibre.org), spoken on their own and not cut out of a sentence. 13 are words of the trial, 109 are ordinary words (among the 20,000
most frequent of film subtitles). [List with licences](../scripts/short_words.tsv);
`https://commons.wikimedia.org/?curid=` with the number in the column *page* leads to the recording and its author. 137 words of 25 other people are kept for the confirmation and are not heard before.

Each word is played into a recorded room, 1.0 s after the start and 0.8 s before the end, and stored in 16 bits as the page does. Eight conditions:

| | Speech, dBFS | Room, dBFS | Question |
|---|---|---|---|
| volume | -20, -30, -42, -55 | always 30 dB less | does the volume matter? |
| voice | -20, -40, -48, -54 | always -60 | does the distance to the room matter? |

**Noted for each:** whether the detector hears the word, how much of it is cut off at the start and the end, whether it counts as short, the text, and how likely the model finds "nothing" as its first token.

**What the model hears instead, to find a remedy:** less or more of the room around the word (0.1, 0.6 s, or 0.8 s only after it), half a second of digital silence around it, the exact position of the word,
less noise (spectral subtraction with the room of the same recording), a search with five beams, and **never nothing**: only if the text is empty, the model is asked again and may not end at once.

**Reading, fixed now**

- Volume is a cause if the right answers of the four *volume* conditions differ by more than 5 points between the best and the worst.
- The room is a cause if *voice -20* has more than 5 points more right answers than *voice -48*.
- The detector is a cause if it misses or cuts more than 5% of the words in *volume -30* or *voice -40*.
- A remedy is worth a confirmation if it brings at least 3 points more right answers over *volume -30*, *volume -42* and *voice -40* together, and loses fewer than a third of what it wins.
  The best one is taken, or the best together with *never nothing*.

## 4. Second run: the confirmation

Only if section 3 finds a remedy. Its exact form is written here before the run. The rule is the one of the [earlier confirmation](https://github.com/MuhammedCanOzkesemen/polyglotspeech/blob/feat/short-commands/docs/short-commands-confirmation.md), unchanged:

1. **Benefit:** more right answers, and the 95% interval over speakers is above zero.
2. **No damage in a set:** the lower end of this interval is not below -1 point in any set.
3. **No new invented text:** at most two more texts for 150 sounds without words and 40 empty rooms.
4. **Sentences:** the word error rate is at most 0.3 points higher.
5. **Time:** the median time is at most 5% longer.
6. **Second attempts:** at least half of the texts that they add are right.

The limits of the trial do not change either: 13 of 20 words and 4 of 4 sentences.

## 5. The tongue twister: cut off, or not recognised?

Two people say this sentence in [recordings of Wikimedia Commons](https://commons.wikimedia.org/?curid=1160149) (CC BY-SA 3.0; the [other one](https://commons.wikimedia.org/?curid=846769) goes on with a second line).
Both go through the whole pipeline: as they are, in a recorded room at two loudnesses, and with 0.05 to 0.4 s cut off at the start or at the end.

- **Cut off** is likely if the complete recordings are right and only the cut ones lose the first or the last word.
- **Not recognised** is likely if complete recordings already have mistakes. The microphone does not matter then.

The limit of the trial is "first and last word right in 4 of 4 sentences". How often ordinary sentences reach this is measured with 120 sentences of the FLEURS validation set. The limit does not change, whatever comes out.
