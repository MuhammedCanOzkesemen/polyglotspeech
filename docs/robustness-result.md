# Noise, rooms, distance and accents: result of experiment C1

Measured on 24 December 2026 on one Kaggle T4 with commit `317c2f6`. Validation data only, no training. Rules, fixed before the run:
[robustness-plan.md, section 10](robustness-plan.md#10-c1-in-detail). Data:
[results/robustness-317c2f60e5d5](../results/robustness-317c2f60e5d5). Every WER was recomputed from the stored texts with a separate program:
76 runs, 36,177 texts, no difference.

## 1. In short

| Question | Answer |
|---|---|
| Models | **Cohere and Bitig stay.** large-v3 is worse in all six main comparisons |
| transcribe.cpp for Cohere | **As accurate as transformers** in every condition |
| Waiting time | Both systems are within the limits |
| Which system? | **The rule proposes none.** Voice detection costs more accuracy in English than allowed, in both systems |
| Confidence | Useful for conversations at the table microphone, for accents and in Turkish. It does not notice words that voice detection removed |
| Wrong language | Whisper small notices it. Between Polish and English no error follows from it, because Cohere writes the language it hears |
| Nobody speaks | Cohere hardly invents text even **without** voice detection (1 of 257 clips). Bitig does for every clip |

## 2. Models

WER in %, without voice detection:

| Set | Cohere | large-v3 | | Set | Bitig | large-v3 |
|---|---|---|---|---|---|---|
| Polish, clean | 2.76 | 5.09 | | Turkish FLEURS, clean | 5.90 | 7.31 |
| Polish, noise 0 dB | 6.18 | 15.31 | | Turkish FLEURS, noise 0 dB | 13.34 | 17.11 |
| Polish, room and noise | 4.63 | 12.74 | | Turkish FLEURS, room and noise | 10.71 | 13.73 |
| English, clean | 4.05 | 4.73 | | MediaSpeech, clean | 14.72 | 17.73 |
| English, noise 0 dB | 6.18 | 11.95 | | MediaSpeech, noise 5 dB | 15.73 | 23.19 |
| English, room and noise | 4.84 | 8.35 | | MediaSpeech, room and noise | 17.69 | 27.63 |
| AMI, headset | 10.42 | 18.91 | | | | |
| AMI, table microphone | 22.00 | 31.04 | | | | |
| EdAcc, accents | 11.07 | 17.13 | | | | |

AMI and EdAcc: segments of at least one second. Main comparisons in capped WER, large-v3 against the default, difference in points with its 95% interval:

| Polish | English | AMI table | EdAcc | Turkish FLEURS | MediaSpeech |
|---|---|---|---|---|---|
| +6.25 (5.16 to 7.39) | +2.86 (2.16 to 3.60) | +9.07 (7.67 to 10.52) | +6.05 (5.07 to 7.14) | +2.72 (1.97 to 3.51) | +8.70 (7.02 to 10.43) |

The distance to the microphone doubles the errors of Cohere (10.4 to 22.0). Noise and rooms cost far less. In EdAcc, Cohere is
better in all 25 accent groups; its worst group with at least 100 words is Indonesian English (23.3%).

## 3. Voice detection

Capped WER with voice detection against without, in points with the 95% interval. The limits are 0.5 on clean speech and 2.0 otherwise.

| | Clean | Difficult |
|---|---|---|
| Polish, Cohere | +0.07 (-0.18 to 0.34) | +0.26 (-0.10 to 0.70) |
| **English, Cohere** | **+0.64 (0.25 to 1.06)** | **+2.60 (1.75 to 3.57)** |
| **AMI table, Cohere** | | **+1.66 (0.69 to 3.01)** |
| Turkish FLEURS, Bitig | +0.07 (-0.37 to 0.53) | +0.12 (-0.41 to 0.67) |
| MediaSpeech, Bitig | -0.51 (-1.45 to 0.39) | +0.05 (-0.61 to 0.68) |

**It is not only the beginning.** Additional errors per 100 words, by where the words are missing:

| | Start | End | Middle | Whole text | Added or changed words |
|---|---|---|---|---|---|
| English, clean | 0.09 | 0.00 | -0.02 | 0.00 | 0.58 |
| English, noise 5 dB | 0.44 | 0.35 | 0.27 | 0.00 | 0.41 |
| English, room and noise | 1.64 | 0.54 | 0.72 | 0.44 | 0.40 |
| AMI table | 0.81 | 0.02 | 0.06 | 1.03 | -0.30 |

- **Difficult English is lost speech.** Example, row 20 with room and noise: without voice detection Cohere writes the whole sentence of 30 words correctly.
  With it only "to the satellite to make it." is left.
- **Clean English is mostly something else.** The model gets slightly different audio and writes "seventy runs" instead of "70 runs", or repeats a slip
  of the speaker. Without the sentences that contain digits the difference is 0.26 points.
- **Nothing warns the user.** With noise at 5 dB, 9 texts lose three or more words, and 8 of them have a confidence of at least 0.90. The model
  is sure about what it heard; it never heard the rest.

## 4. Nobody speaks

Clips with text, of 57 generated and 200 recorded sounds:

| | Without voice detection | With voice detection |
|---|---|---|
| Cohere, Polish | 1 and 0 | 0 and 1 |
| Cohere, English | 0 and 0 | 0 and 1 |
| Bitig, Turkish | **57 and 200** | 0 and 4 |

So the two models need different protection. For Bitig voice detection is necessary and costs no measurable accuracy. For Cohere it protects from almost
nothing here and removes real speech. This agrees with the [model card](https://huggingface.co/CohereLabs/cohere-transcribe-2.0), which reports text for 0.00% of the
clips of HushBench, against 48.71% for the previous release. With 1 of 257 clips, a rate above about 2.2% is unlikely (95%).

**Confidence does not protect Bitig from this:** silence gets "İzlediğiniz için teşekkür ederim." with a confidence of 0.92.

## 5. Confidence

Bad texts (more than 30% of the words wrong) that are found, on the half of the sentences that did not set the threshold:

| | Checks alone | With confidence | Additional false alarms | Rule |
|---|---|---|---|---|
| AMI table, Cohere | 7% | 46% of 148 | 5.2% | useful |
| EdAcc, Cohere | 5% | 55% of 80 | 6.2% | useful |
| Polish, Cohere | 0% | 91% of 33 | **8.0%** | not useful |
| English, Cohere | 0% | 69% of 13 | 4.3% | not decided |
| Turkish FLEURS, Bitig | 0% | 90% of 42 | 4.8% | useful |
| MediaSpeech, Bitig | 7% | 34% of 59 | 4.6% | useful |

- **"Not useful" in Polish is a narrow miss** of the limit for false alarms (7.5%), not a sign that the confidence says nothing. The verdict stays as the
  rule gives it.
- *Found after the run, so only a hypothesis:* one threshold for all four sets, 0.85, finds 30 to 48% of the bad texts and raises a false alarm for
  0.5 to 4.9% of the others.
- **The rule for the systems would propose B**, with the slower transformers, as soon as voice detection is repaired: two of four sets call the confidence of
  Cohere useful.

## 6. Wrong language

| Selected, spoken | Warning | Median confidence | What happens |
|---|---|---|---|
| English, Polish and the reverse | 0 of 50 | 0.99 and 0.98 | Cohere writes the spoken language correctly |
| Polish, Turkish | 16 of 50 | 0.55 instead of 0.99 | unusable text |
| English, Turkish | 6 of 50 | 0.55 instead of 0.99 | unusable text |
| Turkish, Polish or English | 7 and 3 of 50 | 0.60 and 0.57 instead of 0.98 | mostly unusable text |

Language detection with Whisper small passes its rule: at most 2.1% false alarms, at least 98.2% of the wrong selections noticed, about 0.07 s. With the loaded
Bitig it fails: 7.4% false alarms in Polish with loud noise.

## 7. Time and memory

Seconds from the recording to the checked text, median and 95th percentile:

| | Polish | English | Turkish | GPU | Main memory |
|---|---|---|---|---|---|
| A, one user | 0.19 / 0.43 | 0.18 / 0.36 | 0.88 / 1.15 | 7.8 GB | 4.6 GB |
| B, one user | 0.94 / 2.17 | 0.74 / 1.49 | 0.88 / 1.17 | 8.3 GB | 10.1 GB |
| A, four users | 1.44 / 1.89 | 1.41 / 1.81 | 2.07 / 2.49 | | |
| B, four users | 3.86 / 5.45 | 3.58 / 5.01 | 3.73 / 4.77 | | |

A is Cohere in transcribe.cpp, B is Cohere in transformers; both have Bitig in CTranslate2. The advantage of A in GPU memory is only 0.4 GB; in main memory
and with several users it is large.

## 8. Limits

- Noise and rooms are simulated in FLEURS and MediaSpeech. Real distance and natural conversation were measured only in English.
- AMI has 21 speakers, so its intervals are approximate.
- The protection against text without speech was tested on clips that contain nothing else. Long silence before or after speech is not tested.
- Next: which voice detection keeps the speech, and C2 with real microphones.

## 9. System A or B: open, with a third option

Assessment, not a measurement. **A is the first candidate for speed, but it gives up the only warning that works for conversations and accents.** Both
systems are within the limits for the waiting time, so speed alone does not decide it.

| Option | For | Against |
|---|---|---|
| A: transcribe.cpp | About 5 times as fast for Polish and 4 times for English; 5.5 GB less main memory | No confidence |
| B: transformers | Confidence, already measured, within the limits | 3.6 to 3.9 s with four users at once |
| **C: a fast engine that also gives confidence** | Both | Has to be built or tested first |

Ways to C, none of them measured:

1. **Add token probabilities to transcribe.cpp.** The [request](https://github.com/handy-computer/transcribe.cpp/issues/164) was closed, but the maintainer is
   open to a well-designed contribution for all model families. This fits the [planned C++ contribution](contributions-plan.md).
2. **[CrispASR](https://github.com/CrispStrobe/CrispASR)**, MIT licence, supports this model. It documents confidence for the first Cohere model; for this one it is not
   verified. The project is young and changes quickly.
3. Make transformers faster, for example by batching several users.

**Order:** repair the voice detection first, because it concerns every option. Until C exists, B is what the rule of C1 supports.
