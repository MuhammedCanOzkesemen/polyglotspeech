# Words out of nothing: why it happens, and what stops it

Status: cause measured. **The rule of section 3 is built but switched off:** on other microphones it loses right Polish answers, 65 to 29 in a telephone band. Cause and successor:
[sound-check.md](sound-check.md). Turkish needs another remedy ([section 4](#4-turkish)). Written on 25 December 2026.

In the first trial with a real microphone, silence became "And." and typing became "Altyazı M.K.". Nothing of the trial was stored, so the study repeats the
situation with public recordings: [scripts/silence_study.py](../scripts/silence_study.py), texts in [results/silence-88d0001](../results/silence-88d0001).
No training, no test split.

## 1. Cause

**It is not the noise of the room.** Of 960 quiet rooms (-75 to -50 dBFS), 10 passed the detector, all with a real sound in them. Steady noise, artificial clicks and
artificial breaths never passed, although the detector hears every recording at the same loudness.

**It is short, real sounds**, above all those of the speaker. Share that passes the detector:

| Sound | Passes |
|---|---|
| Breath, sigh, gasp, sniff | 37% of 476 |
| Cough, throat, sneeze, laughter | 66% of 500 |
| Typing, writing, tapping, paper | 7% of 400 |

Then the model has to write something. Bitig, a Whisper model, wrote text for all 25 of these recordings, mostly "Altyazı M.K.", the signature of a subtitle
maker. Whisper learned from subtitles. Cohere wrote text for 25 of 60 in English and 9 of 60 in Polish.

## 2. Alternatives

"Answers" are single words that pass the detector now. "Invented" are texts without speech.

| Alternative | English: invented, right | Polish: invented, right | Assessment |
|---|---|---|---|
| Nothing | 25, 84 | 9, 42 | |
| Detector at least 0.9 sure | 11, 83 | 6, 42 | helps, not enough; misses 10 points of the answers from a far microphone |
| Confidence at least 0.8 | 14, 84 | 3, 34 | loses a fifth of the Polish answers |
| Always listen twice, both texts equal | 1, 78 | 1, 28 | loses a third of the Polish answers |
| **Listen twice only if the detector is less than 0.98 sure** | **5, 84** | **1, 41** | **chosen** |

Not chosen without a table: longer minimum of 0.25 s (loses more than a quarter of the Polish answers), limited amplification (removed 1 of 10), distance from the room noise
(the sounds are as loud as answers). A list of forbidden phrases would hide the known cases only, and "Yes." is on nobody's list.

## 3. The rule

If the speech is shorter than 1.5 s and the detector is less than 0.98 sure, the model hears it a second time with 0.3 s more on both sides. Different words mean that
the text is withheld, and the page asks the user to repeat (`unconfirmed`).

- What is left is "Hmm." and "Mm-hmm.", for sighs and throats: a fair description, not an invented word.
- 5% of the short English answers and 11% of the Polish ones are heard twice, which takes about one more second on a processor. Sentences never are.
- It does not repair wrong words: 4 of 5 wrong English answers and all 10 wrong Polish ones stay, with the note to check them.

## 4. Turkish

The same rule keeps 20 of 25 invented texts. Whisper fills every recording up to 30 s with silence, so more audio changes nothing for it, and it repeats
"Altyazı M.K.". Its confidence does not help either: 0.82 to 0.95 for that phrase, 0.52 to 0.96 for right answers. The rule is therefore off in Turkish, where the
text is only marked as uncertain. A remedy is measured in the study of the Turkish waiting time.

## 5. Limits

- The limit of 0.98 was chosen on these recordings. Divided by source, both halves improve (English 9 to 1 and 16 to 3 without the limit of 1.5 s, Polish 2 to 0 and 7 to 1),
  but 60 recordings per language show an effect, not a rate.
- The texts for sounds come from recordings that had already passed the detector, not from everyday use.
- A distant voice passes in 98% of the cases, and should: it is speech.
- We do not know which sound became "And." in the trial. Only a repeated trial can confirm the fix.
