# Voice detection: why it loses speech, and what to do

Status: the cause is measured, **the solution is not confirmed with transcripts yet**. Written on 24 December 2026. The rules in section 4 are fixed
before the run.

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
