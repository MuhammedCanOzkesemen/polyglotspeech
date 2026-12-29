# Single Polish words at a normal loudness

Status: **both trials with a native speaker missed the same two limits; nothing is merged because of them.** The study shows that noise hides short words, but **the second trial does not support noise of the room as the reason
in our trials** (section 10). No repair passed, and the product is unchanged. Sections 3 to 5 and 7 were written before their runs.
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

- **In this study the room is the cause.** A voice closer to the noise of the room loses 16 points from 40 to 12 dB. Empty answers appear at 12 dB and below. In the trial, 7 of 40 words were empty and 21 right, which looks like this range.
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

**Why nothing is written.** All 27 empty answers are the same: a space, then the end, with a confidence between 0.37 and 0.95 (median 0.74). The model decides that there is no word. This is the behaviour that also keeps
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

- **The product does not change.** In the study, louder speech helps because it is further from the noise of the room. A microphone closer to the mouth does the same.
- **What the trial cannot tell:** how far the voice was over the room. The next one measures it first.

**The short repeat, about 5 minutes for each microphone.** Same branch, same command, same limits.

1. **Before the codespace is opened:** measure 3 seconds of the room and one sentence at a normal loudness, in the browser and without sending anything. Go on if the headset is at least 20 dB over the room. If not, move the microphone
   closer or raise the input level of Windows, and measure again. The laptop stays at arm's length, whatever it shows.
2. **Part A,** the 20 words, once each, at a normal loudness: at least 13 right, and none wrong without a note.
3. **Part C,** the 4 sentences, only after "Speak now.": 4 of 4. If one is incomplete, the recording on the page is played at once: is the word missing there too?
4. The native speaker reads the five corrected texts of the page.

Commands, sounds and English met their limits with this version and are not repeated. **If the headset is over 20 dB and still misses the 13 words, the room was not the reason in the trial,** and the next step is the model and not the microphone.

## 10. The second trial

The same speaker, branch, words, sentences and limits as in the first one. Reported by the owner on 28 December 2026 as counts.

| | Headset, first | Headset, second | Laptop, first | Laptop, second | Limit |
|---|---:|---:|---:|---:|---:|
| Right words of 20 | 10 | **8** | 11 | **13** | 13 |
| Wrong without a note | 0 | 0 | 0 | 0 | 0 |
| Nothing written | 4 | 1 | 3 | 1 | counted |
| First and last word, of 4 sentences | 3 | **3** | 3 | **3** | 4 |
| Commands, of 8 | 8 | not repeated | 8 | not repeated | 6 |
| Voice over the room | not measured | 74 dB | not measured | 68 dB | |

**The trial is not passed.** One limit is now met on the laptop, two are missed on the headset, and one on the laptop. The limits are not changed afterwards.

**What it says**

- **Single words: 21 of 40 right, both times.** The differences between the microphones, 8 to 13, can be chance. This is close to the 150 of 280 with simulated microphones ([sound-check.md](sound-check.md)). It is a limit of the
  system and no accident. All wrong words had a note.
- **Our explanation was not confirmed.** Section 9 said: if the headset is over 20 dB and still misses the words, the room was not the reason. That is the case.
- **The measured room cannot be real.** It was -119 and -115 dBFS. One step of 16 bits is about -90 dBFS, and rooms are far louder. Something silences the microphone between words before the browser gets the sound. The page
  asks the browser for unprocessed sound, but it cannot switch off what Windows does. On the computer of the trial, Windows lists a noise suppression of the maker (*Elevoc Audio Effects*) for the built-in microphone.

**The tongue twister** became *„Głyszczył się nie chrząszyliśmy w szczecinie."*, marked as uncertain. The owner heard in the recording itself that a part was missing, on both microphones.

- **It is lost before our program.** The page plays exactly the sound that it sends. It keeps every block from the opening of the microphone to 0.3 s after the button.
- **Pressing too early or too late is unlikely.** The recording has 6.0 s, and the sentence takes about 3 s.
- **Likely, not proven:** the noise suppression takes the soft hissing sounds (*w, sz, cz, trz*) for noise. It would also explain why louder words are recognised. The proof is one comparison: the same sentence with the sound effects of
  Windows switched off. It is a diagnosis and no third trial.
