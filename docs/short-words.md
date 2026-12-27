# Single Polish words at a normal loudness

Status: **measured on 27 and 28 December 2026. The cause is known, no repair passed, and nothing changes in the product.** Sections 3 to 5 and 7 were written before their runs.
No training, no final test set. The model, the reference and the branch of the trial stay as they are.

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

## 4. Second run: the confirmation (not needed, see section 8)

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

## 6. Result of the first run

[Run](https://github.com/MuhammedCanOzkesemen/polyglotspeech/actions/runs/52183960848) of 27 December 2026. Right answers of 122 words, with the pipeline of the product:

| Speech over the room | 40 dB | 20 dB | 12 dB | 6 dB |
|---|---:|---:|---:|---:|
| Right | 82 | 76 | 62 | 52 |
| Heard, but nothing written | 0 | 1 | 6 | 17 |

| Volume, always 30 dB over the room | -20 | -30 | -42 | -55 dBFS |
|---|---:|---:|---:|---:|
| Right | 83 | 83 | 80 | 74 |
| Heard, but nothing written | 0 | 0 | 1 | 2 |

- **The room is the cause.** A voice closer to the noise of the room loses 16 points from 40 to 12 dB. Empty answers appear at 12 dB and below. In the trial, 7 of 40 words were empty and 21 right, which looks like this range.
- **The volume matters only when it is very low.** By the rule it is a cause too (7 points), but only 2 of these points are lost down to -42 dBFS. The rest is lost at -55 dBFS, where a 16-bit recording has few steps left for the sound.
- **The detector is not the cause.** It missed 1 of 122 words and cut none.
- **No remedy is worth a confirmation.** The best one, half a second of digital silence around the word, wins 31 and loses 16 of 366 answers: 4.1 points more, but more than a third is lost again, and one person has 12 of the 15.
  Five beams change nothing (+0.3), less noise and another cut make it worse. Forbidding the end as the first token changes nothing either: the model does not end at once (section 8).

## 7. One more look, fixed before its run

What does the model write when no word is left? And one last remedy, chosen after section 6 on the same recordings: **if the speech is short and the text is unsure (confidence below 0.9, the limit of the page), the word is read again
with half a second of silence around it, and the surer text stays.** The rule of section 3 decides again, for *volume -30*, *volume -42* and *voice -40*: at least 3 points more, and fewer than a third lost.
Because one person carried the last result, the gain must also stay above zero without the person who gains most. If this fails, there is no confirmation, and the other half of the words stays unheard for a later idea.

## 8. Results of the second look and of the sentences

**The second look fails.** [Run](https://github.com/MuhammedCanOzkesemen/polyglotspeech/actions/runs/52189618408): 12 answers won, 4 lost of 366, which is 2.2 points and not 3. No remedy reaches the confirmation, so there was none, and
the 137 words of the other 25 people were not transcribed.

**Why nothing is written.** All 27 empty answers are the same: a space, then the end, with a confidence of 0.65 to 0.95. The model does not fail there, it decides that there is no word. This is the behaviour that also keeps
coughs and empty rooms without text, so forcing a text would work against the limits for silence and sounds.

**The tongue twister** ([run](https://github.com/MuhammedCanOzkesemen/polyglotspeech/actions/runs/52181776498)): the first and the last word are right in every complete recording, also at 15 dB over the room. They change only after a cut:

| Cut off | Recording with only this sentence |
|---|---|
| up to 0.15 s at the start, up to 0.3 s at the end | complete |
| 0.2 s at the start | the first word *w* is missing in 2 of 3 conditions |
| 0.4 s at the end | *czcinie* and not *trzcinie* |

By the rule of section 5 the start or the end was probably missing or hardly spoken, and the model is not generally unable to write this sentence. **This is not proven:** nothing of the trial was stored, and two speakers are few.
The page and the detector cut nothing off a sentence. Only sound from before the microphone opens is lost, and "Speak now." appears after that.

**The limit "4 of 4".** In 110 of 120 ordinary, clean sentences the first and the last word are right. At this rate, four in a row succeed in about 7 of 10 trials. The limit stays, but one miss says little about the system.

## 9. What follows

- **The product does not change.** Louder speech helps because it is further from the noise of the room. A microphone closer to the mouth does the same.
- **What the trial cannot tell:** how far the voice was over the room. The next one measures it first.

**The short repeat, about 5 minutes for each microphone.** Same branch, same command, same limits.

1. **Before the codespace is opened:** measure 3 seconds of the room and one sentence at a normal loudness, in the browser and without sending anything. Go on if the headset is at least 20 dB over the room. If not, move the microphone
   closer or raise the input level of Windows, and measure again. The laptop stays at arm's length, whatever it shows.
2. **Part A,** the 20 words, once each, at a normal loudness: at least 13 right, and none wrong without a note.
3. **Part C,** the 4 sentences, only after "Speak now.": 4 of 4. If one is incomplete, the recording on the page is played at once: is the word missing there too?
4. The native speaker reads the five corrected texts of the page.

Commands, sounds and English met their limits with this version and are not repeated. **If the headset is over 20 dB and still misses the 13 words, the room was not the reason in the trial,** and the next step is the model and not the microphone.
