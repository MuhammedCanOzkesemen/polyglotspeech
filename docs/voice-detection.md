# Voice detection: why it loses speech, and what to do

Status: the cause is measured, and **C1b confirmed a solution with transcripts: _gate_** (section 5). The default setting is not changed yet. Sections 1 to 4
were written on 24 December 2026, before the run.

## 1. The problem

In [experiment C1](robustness-result.md#3-voice-detection) voice detection cost Cohere 2.6 points of WER in difficult English and 1.7 points at the
table microphone. In Polish and Turkish it cost nothing measurable. Beginnings, ends and whole sentences disappeared although the model transcribes the
same recordings correctly without it.

## 2. The cause: quiet recordings

[scripts/vad_study.py](../scripts/vad_study.py) ran only the detector, on the recordings of C1. Data:
[results/voice-detection-study-5443fdc2ec87](../results/voice-detection-study-5443fdc2ec87). Speech is what the detector finds in an easier version of the same recording: the clean one, or the headset.

| | Median level | Speech missed with room and noise |
|---|---|---|
| English FLEURS | **-59 dBFS** | 3.29% |
| Polish FLEURS | -34 dBFS | 0.32% |
| Turkish FLEURS | -29 dBFS | 0.26% |
| AMI, table microphone | -36 dBFS; **-53 dBFS** where speech was removed | 2.99% |

- **The language is not the reason.** The English FLEURS recordings are about 25 dB quieter than the Polish ones, and Silero VAD misses quiet speech.
- **The texts confirm it.** With room and noise, 28 English texts lost three or more words in C1. In 26 of them the detector had removed more than half a second
  of speech. AMI: 22 of 26.
- So the English result of C1 is partly a property of this data set. It is still a real risk: a laptop on a table is quiet too.

## 3. Settings compared

Share of speech that is missed, and recorded sounds (of 200) that are taken for speech:

| Setting | English, room and noise | English, noise 0 dB | AMI table | Sounds taken for speech |
|---|---|---|---|---|
| **Today**: threshold 0.5, padding 0.3 s | 3.29% | 4.02% | 2.99% | 4 |
| Padding 0.6 s | 2.63% | 3.16% | 2.17% | 4 |
| Padding 1.0 s | 2.00% | 2.37% | 1.63% | 4 |
| Threshold 0.35 | 1.44% | 1.96% | 1.82% | 15 |
| Threshold 0.2 | 0.29% | 0.28% | 0.61% | **47** |
| Threshold 0.1 | 0.01% | 0.07% | 0.18% | **126**, and 27 of 57 generated ones |
| **Equal loudness** (-20 dBFS), threshold 0.5, padding 0.3 s | **0.05%** | **0.47%** | **0.67%** | **4** |
| Equal loudness, padding 0.6 s | 0.02% | 0.28% | 0.35% | 4 |

- **More padding repairs little.** It extends speech that was found; most of the loss is speech that was not found at all.
- **A lower threshold works, but lets noise through.** This matters most for Turkish, where every such sound becomes text.
- **Equal loudness removes the cause** and costs no additional false alarm on these 257 sounds. Only the detector hears the louder audio; the model
  still gets the original.

*Limit:* the definition of speech uses the same detector at -20 dBFS on the easy recording, which favours equal loudness a little. The texts have to decide.

### Alternatives that were considered

| Alternative | Assessment |
|---|---|
| **No voice detection for Cohere** | Serious candidate. Cohere wrote text for 1 of 257 sounds without it |
| **Detection as a gate**: it decides only whether somebody speaks; the model hears the whole recording | Serious candidate. Beginnings cannot be lost. Unknown: what the models do with silence around speech |
| [FireRedVAD](https://github.com/FireRedTeam/FireRedVAD), Apache 2.0 | Good published results, from its authors. Only if equal loudness fails: it would be one more model to maintain |
| [TEN VAD](https://github.com/TEN-framework/ten-vad) | Excluded: its licence forbids uses that compete with the publisher |
| MarbleNet (NVIDIA) | Own licence of the publisher, no evidence of an advantage here |

## 4. Confirmation with transcripts (C1b): rules

Fixed before the run. [notebooks/voice_detection.ipynb](../notebooks/voice_detection.ipynb), about 2.5 hours on one T4 (*estimated* from the times of C1), validation data only,
no training.

**Modes:** *none*; *leveled* (only detected speech, detector at equal loudness); *gate* (whole recording if it contains speech, detector at equal loudness).
Cohere runs in transcribe.cpp, which C1 found to be as accurate as transformers. Bitig runs in CTranslate2.

**Data:** FLEURS in three languages and MediaSpeech as in C1; AMI table microphone; **EdAcc, which was not used to find the solution**. New is the condition
*waiting*: up to 5 s of a quiet room before and after the speech, as when somebody presses the button early.

**A mode passes** for a model if, on all of its sets,

1. a loss against *none* above 0.5 points (clean) and 2.0 points (difficult, and separately *waiting*) is ruled out, in capped WER with the 95% interval, and
2. at most 2% of the sounds without speech get text, for generated and recorded sounds separately. This also applies to *none*.

**Choice per model:**

- Both *leveled* and *gate* pass: *leveled*, unless *gate* is better on at least one set and no worse on the others.
- Otherwise the one that passes; then *none* if it passes the second condition; otherwise nothing is proposed.

## 5. Result of C1b

Run on 24 December 2026 with commit `c2c62e0` on one Tesla T4. Data: [results/voice-detection-c2c62e05319a](../results/voice-detection-c2c62e05319a).
All checks of the notebook passed. A separate program counted the errors of all 23,787 transcripts again without a difference.

**The rules propose *gate* for both models.** Capped WER in percent:

| | None | Leveled | Gate |
|---|---|---|---|
| Polish FLEURS: clean / difficult / waiting | 2.75 / 4.21 / 2.81 | 2.88 / 4.34 / 2.83 | 2.75 / 4.21 / 2.81 |
| English FLEURS: clean / difficult / waiting | 4.05 / 4.80 / 4.09 | **4.53** / 5.19 / 4.36 | 4.05 / 4.80 / 4.09 |
| Turkish FLEURS: clean / difficult / waiting | 5.90 / 9.79 / 6.68 | **6.05** / 9.88 / 5.96 | 5.90 / 9.79 / 6.68 |
| Turkish MediaSpeech: clean / difficult | 14.72 / 16.71 | 14.30 / 16.87 | 14.72 / 16.71 |
| AMI table, from 1 s | 19.27 | 19.48 | 19.28 |
| EdAcc, from 1 s | 11.04 | 11.25 | 11.04 |
| Sounds with text, of 257: Cohere, Polish / English | 1 / 0 | 1 / 1 | 0 / 0 |
| Sounds with text, of 257: Bitig | **257** | 4 | 4 |

- ***Leveled* fails for both models.** In bold: a loss above 0.5 points on clean speech is not ruled out. Equal loudness repaired most of the loss of C1, but
  cutting the audio still costs a little.
- ***Gate* loses nothing where it hears speech**, because the model then gets the whole recording.
- **Bitig needs detection.** Without it, every sound without speech became text. With it, 4 of 200 recorded sounds did, which is exactly the limit of 2%.

### Short answers are the remaining weakness

Segments under one second were counted separately and are not part of the rules. There *gate* and *leveled* remove real words:

| Under 1 s, 200 segments each | WER none | WER gate | Texts removed by the gate | Of these, correct without detection |
|---|---|---|---|---|
| AMI table | 52.26 | 60.00 | 50 | 23 |
| EdAcc | 47.23 | 52.77 | 55 | 20 |

Most of the correct ones are "yeah", "yes" and "okay". A product must therefore not drop such a recording silently, but say that no speech was found.
Cohere hardly invents text, so it could also run without detection. That idea comes from these results, so it needs its own confirmation.

### System B with the gate

C1b ran Cohere in transcribe.cpp (system A). System B runs it in transformers, because only that gives a confidence. No new run is needed for the comparison:

- The gate never changes a text. In all 6,753 cases where it opened on clean, difficult and conversational recordings, the text was identical to *none*.
- The detector does not depend on the engine. So the texts of B with the gate follow from the [texts of C1](../results/robustness-317c2f60e5d5) and the decisions of C1b.

| Capped WER, engine of B | None | Gate |
|---|---|---|
| Polish FLEURS: clean / noise 5 dB / room and noise | 2.76 / 3.82 / 4.63 | 2.76 / 3.82 / 4.63 |
| English FLEURS: clean / noise 5 dB / room and noise | 4.05 / 4.73 / 4.84 | 4.05 / 4.73 / 4.84 |
| AMI table: from 1 s / under 1 s | 19.29 / 52.26 | 19.30 / **60.00** |
| EdAcc: from 1 s / under 1 s | 11.03 / 47.49 | 11.04 / **53.03** |

Turkish is the same in A and B: Bitig in CTranslate2, as measured above.

*Limits:* this is calculated, not run. The condition *waiting* was measured only with transcribe.cpp. The waiting time of B with the gate was not measured either.

**Assessment:** B with the gate is the best supported choice for the first product: no measurable loss from 1 s, and a confidence for a warning. It needs a
clear message when the gate stays closed. The decision is open until it is approved.

### Not shown

Real microphones (C2), and short answers in Polish and Turkish: AMI and EdAcc are English.
