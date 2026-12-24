# How do the finalists behave outside clean recordings? Plan for experiment C

Status: **C3 is measured ([engine-comparison.md](engine-comparison.md)); C1 is prepared, not run**. Rules and limits were fixed on
23 December 2026, before the first measurement. B2 has answered which
models take part; the resulting changes are in [section 9](#9-changes-after-b2). No training, no test split.

## 1. Question

Large-v3 and large-v3-turbo differ by 0.4 to 0.6 points on clean read speech. Which one goes into the
product when the microphone is far away, the room is loud, the accent is unfamiliar and the speech is
spontaneous, and does the complete system answer fast enough?

**Quality comes first. Latency is a limit, not a goal in itself.**

| Part | Question | Decides |
|---|---|---|
| **C3** | Which engine runs the model, and is the whole system fast enough? | the engine; whether a model meets the limit |
| **C1** | How much accuracy is lost under controlled and real difficult conditions? | the model |
| **C2** | What fails with our own microphones? | nothing about the model; it finds failures |

**Order: C3, C1, C2.** The engine comes first because it changes the text. On
[Hush-Bench](https://huggingface.co/datasets/udgamlabs/hush-bench) the same turbo weights invent text on 58%, 83%
or 87% of clips without speech, depending on the library. C1 must therefore use the engine that the product uses.

## 2. C1: automatic test

| Condition | Data | Licence | Limit of the evidence |
|---|---|---|---|
| Far microphone and noise; Polish, English, Turkish | FLEURS validation with real room responses (RIRS_NOISES) and MUSAN noise | CC BY 4.0, Apache 2.0, CC BY 4.0 | simulation, read speech |
| Close and distant microphone, same meetings | AMI validation, headset and table microphone | CC BY 4.0 | English only |
| Accents, natural conversation | EdAcc validation | CC BY-SA 4.0 | English only |
| Many users' own microphones | Common Voice dev, three languages | CC0 | read speech |
| Spontaneous Polish | AZON part of BIGOS, if its access terms allow this use | to be checked before download | small, one subject area |

**Degraded FLEURS**, five versions of all 1,070 utterances: noise at 10, 5 and 0 dB; room; room with noise at
10 dB. Noise and room are drawn once with a fixed seed, so both models hear identical audio. Competing talkers
were measured in B.

**AMI and EdAcc** have about 13,100 and 9,800 validation segments. A subset is drawn once with a fixed seed,
balanced over speakers, 1,000 segments each. Segments below one second are counted separately, because a single
wrong word there means a WER of 100%.

**Reported:** WER with substitutions, deletions and insertions; loss compared with the clean version of the same
utterance; the worst accent group next to the average; loops. Intervals are resampled by speaker where the
speaker is known.

**Audio without speech** is reported in separate groups that are never added up: generated silence and noise,
recorded noise, music, human sounds without words, and the room recordings of C2. Limits and the comparison
with and without voice detection are part of [experiment D](hallucination-plan.md).

**Gaps that stay open.** No large set of spontaneous Polish or Turkish with a suitable licence was found, and none
with accented Polish. PELCRA for BIGOS is CC BY-NC-ND and is not used without permission from its owners.
VoxPopuli `en_accented` has only a test split and stays reserved for the final test.

## 3. C2: pilot with our own recordings

The only data that no model can have seen. The pilot has **one speaker, the project owner**.

| Topic | Decision |
|---|---|
| Devices | phone, laptop and headset record **at the same time**, so a difference comes from the device and not from the speaker. The [recorder](../tools/recorder.html) finds the recordings in the file of the phone |
| Browser | the headset recording is repeated through the browser with noise suppression, echo cancellation and gain control on and off, because browsers normally switch them on |
| Content per language | 20 newly written sentences with names and numbers; 20 short answers ("tak", "evet", "yes"); 3 minutes of free speech; 10 quiet sentences. Once: 1 minute of the room without speech |
| Reference text | for free speech a person writes it **before** seeing any model output |
| Result | WER per device, and a list of failures with their cause |

**What it cannot show.** One speaker says nothing about other people, so C2 never ranks the models. In B even 338
utterances left about ±0.6 points of uncertainty.

How to record and measure: [microphone-test.md](microphone-test.md).

### Privacy

A voice recording is personal data; the
[EDPB](https://www.edpb.europa.eu/system/files/2021-07/edpb_guidelines_202102_on_vva_v2.0_adopted_en.pdf) calls voice data
inherently biometric.

1. Recordings stay on the owner's devices. **Nothing is uploaded to any cloud platform without the owner's
   explicit approval at that moment**, which names the platform, the files and the date of deletion.
2. The measurement itself needs that approval: models do not run on the Windows machine, so they can only hear the
   recordings on a platform such as Kaggle, in a private dataset.
3. Audio and transcripts never go to GitHub, and neither do reports that quote them. Published are numbers only.
4. After the measurement the uploaded copy is deleted, and the deletion is checked.
5. Other people take part only after a separate decision, with written consent and the right to withdraw.
6. The recordings contain no real names, addresses or account data.

## 4. C3: engine and end-to-end latency

**C3 needs something to measure.** Before it starts, a minimal pipeline is built without a user interface: decoding, voice
detection with the settings fixed in the [hallucination plan](hallucination-plan.md#3-plan-three-layers), model, output
checks. It records the time of every stage, and later becomes the core of the product.

**Limits: median at most 1.5 s, 95th percentile at most 3 s**, for the complete system.

| | Definition |
|---|---|
| Clock starts | when the person stops speaking. With a record button: when the button is pressed. Hands-free: at the last sound, so the wait that detects the end of speech counts |
| Clock stops | when the final text is available to the user |
| Included | transfer, audio decoding, voice detection, model, output checks |
| Reported separately | cold start and queue of the hosting platform; network, because it depends on the user |
| Data | 50 validation utterances **per language**, one at a time. Languages are never pooled or inferred from each other. The result per length: below 5 s, 5 to 15 s, 15 to 30 s |
| Hardware | one T4 for the decision, the demo GPU for information |

**The limit is tighter than it looks.** B measured the model alone, **in Polish only**:

| Model alone, one T4, Polish | Median | 95th percentile | Left for everything else (median) |
|---|---|---|---|
| large-v3 | 1.32 s | 2.34 s | 0.18 s |
| large-v3-turbo | 0.40 s | 0.58 s | 1.10 s |

Hands-free operation that waits 0.5 s for the end of speech would put large-v3 at about 1.8 s (*calculated*), above the
limit. So large-v3 needs a faster engine to qualify there.

| Engine | Why |
|---|---|
| transformers, FP16 | reference, used in A and B |
| faster-whisper (CTranslate2, MIT), FP16 | about 1.8 times as fast in its own benchmark |
| faster-whisper, INT8 with FP16 | less memory; only if FP16 passes |
| whisper.cpp (MIT), FP16 | the later [C++ engine](contributions-plan.md#5-c-speech-engine) uses it, so its accuracy is tested only once |

An engine passes if a loss is ruled out on each of the four clean sets (limit in section 5) and it adds no loops. Text
without speech is compared as well.

## 5. The rule

### No demonstrated loss is not proof of no loss

An interval from -1 to +4 points contains zero and still allows a serious loss. So every comparison has one of four results, and
the acceptable loss is fixed here, before the data exist:

| Result | Condition |
|---|---|
| **better** | the 99% interval of the difference lies completely on the good side |
| **loss ruled out** | the upper end of the 95% interval is below the limit in the next table. A smaller, real loss is possible and is reported |
| **loss shown** | the 95% interval lies completely on the bad side and reaches the limit or more |
| **not decided** | everything else. **It counts as not passed**, never as equal |

| Comparison | Largest acceptable loss in WER | Reason |
|---|---|---|
| Another engine or INT8, same model, clean sets | **0.5 points** | the user gains only speed, so little may be lost |
| Voice detection and output checks, clean sets | **0.5 points** | the same |
| Another model or an adapter, clean sets | **1.0 point** | as in B |
| Degraded FLEURS, AMI table microphone, EdAcc, babble | **2.0 points** | as in B; the error rate is several times higher there |
| Loops, share of utterances, every comparison | **0.5 percentage points** | a loop makes a transcript useless |

**Loops are counted separately.** In B, one loop of 220 errors widened the 95% interval in babble from ±1.7 to ±6.6 points. No limit could be
tested with that. In the difficult conditions an utterance therefore contributes at most as many errors as it has reference words, and loops
have a limit of their own. **Standard WER and capped WER are always reported together**; the limits apply to the capped one in the
difficult conditions and to the standard one on clean speech.

**Can the limits be tested?** If two models are truly equal, a limit of 2 points is met with a probability of 98% when the interval is ±1.0
points wide, 74% at ±1.5 and 50% at ±2.0 (*calculated*). About ±1 to ±1.5 is expected here, estimated from B. If C1's trial run shows wider
intervals, more AMI and EdAcc segments are drawn **before** any model difference is looked at.

### Choosing the model

Large-v3 is the default, because it was the more accurate model in B. For each model the fastest engine that passed is used.

1. **Another model replaces it on quality** if it is *better* in at least one of the five main comparisons and *loss ruled out* holds in all
   others. The five are degraded FLEURS in Polish, in English and in Turkish (each pooled over its five versions), AMI table microphone, and EdAcc.
   Five comparisons at 99% keep the chance of a false advantage at 5% or less overall.
2. **Latency is a condition.** If large-v3 misses a limit of section 4 with every engine, turbo is the candidate, and its loss is stated
   openly. If that loss exceeds a limit above, a faster way to run large-v3 is examined first.
3. **Otherwise large-v3 stays.**

All other numbers describe and explain; they do not decide. The rule proposes, people decide.

## 6. What C must record for later work

- **The probability of every token**, for both finalists. Without it nobody can check later whether the system can
  mark its own uncertain words.
- **Names, separately.** A first look at B's stored transcripts: words written with a capital letter inside a sentence have
  a WER of 15 to 20% with large-v3, all other words 3.5 to 5.5%. This is a rough automatic rule on FLEURS,
  found after the fact, so C repeats it.
- Engine, version, settings and a checksum of the audio, as in B.

## 7. Cost and limits

| Part | GPU time on one T4 (*estimate*) |
|---|---|
| C3 | 1.5 to 2 h with four engines |
| C1 | 2 to 3 h for both finalists, more if Cohere joins |
| C2 | below 0.5 h |

- Everything is free on Kaggle. MUSAN is a download of 10 GB.
- Simulated rooms are a substitute. One [study in English](https://arxiv.org/html/2609.38897) found them 1.7 points away
  from measured rooms on average, but up to 12.7 points for fragile systems.
- Accents and natural speech are measured in English only. A good result there does not prove the same for Polish or Turkish.
- Whisper may know public recordings from its training. Only C2 excludes that.

## 8. Open decisions

| Topic | Proposal |
|---|---|
| Cohere Transcribe 2 in C | yes, for Polish and English ([section 9](#9-changes-after-b2)) |
| Live text while speaking | not in the first version |
| Access to AZON through BIGOS | check the terms first; the owner accepts them personally |

## 9. Changes after B2

Status: **accepted on 23 December 2026**. Where it differs from sections 1 to 8, this section is valid. Reason:
[B2](cohere-comparison-plan.md#8-result) proposes Cohere Transcribe 2 for Polish and English, and faster-whisper cannot run it.

### Who takes part

| Language | Default | Challenger |
|---|---|---|
| Polish, English | Cohere Transcribe 2 | large-v3, which takes over if Cohere fails a limit |
| Turkish | large-v3 | large-v3-turbo and [Bitig Large 1.0](https://huggingface.co/turkish-sa-asr/bitig-large-v1.0) (Apache 2.0, large-v3 trained further on Turkish) |

The rule of section 5 is applied **per language** instead of once for all three. Degraded FLEURS in Turkish decides about Turkish;
degraded FLEURS in Polish and English, AMI and EdAcc decide about Polish and English.

### C3: engines

| Engine | Cohere | Whisper | Role |
|---|---|---|---|
| transformers, FP16 | yes | yes | reference; one engine for both |
| [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp) (MIT, C++), FP16 | yes | yes | one engine for both; tried instead of whisper.cpp, which has no Cohere. **It is not chosen before its accuracy and speed are shown** |
| CTranslate2, FP16: the engine inside faster-whisper, called directly | no | yes | only for Turkish, next to Cohere in transformers |
| 8 bit version of an engine | | | only if its FP16 version passes |

If it passes, transcribe.cpp also becomes the base of the C++ comparison, so the engine is tested only once. It is younger than whisper.cpp.
Its makers publish FLEURS results for all our languages, but only for the 8 bit files, on the test split and with another normaliser. So the
comparison with transformers on our data has to be made here.

**Preference: one engine for both models.** Two engines are chosen only if they lower the median latency by at least 15% or the memory
by at least 30%, the same threshold as for the [C++ engine](contributions-plan.md#5-c-speech-engine).

### C3: steps

| Step | Question | Data (validation only) | Stops if |
|---|---|---|---|
| 0. Preparation, no GPU | Can the pipeline choose the model by language, and does it return token probabilities? | tests in CI | |
| 1. Trial, about 20 minutes | Does transcribe.cpp build on Kaggle with CUDA? Do both models load? Does it return probabilities? | 16 utterances per language | an engine that does not run is dropped and reported |
| 2. Accuracy | Loss ruled out at 0.5 points, no more loops? | Cohere: Polish FLEURS, MLS, English FLEURS. Whisper: Turkish FLEURS | the engine fails |
| 3. Speed of the whole system | Median at most 1.5 s, 95th percentile at most 3 s, with both models loaded? | 50 utterances per language, by length; languages alternate; 1, 2 and 4 requests | the limit is missed with every engine |
| 4. Wrong language selected | Do the output checks notice it? | 50 Turkish utterances sent as Polish, 50 Polish sent as Turkish | report only |

**Expected**, *calculated* from B2 for the model alone plus 0.5 s for detecting the end of speech (hands-free).
**Polish only**; nothing can be said about English and Turkish yet:

| transformers, FP16, Polish | Median | 95th percentile |
|---|---|---|
| Cohere | 1.52 s | 2.23 s |
| large-v3 | 1.82 s | 2.84 s |
| turbo | 0.91 s | 1.08 s |

So even Cohere narrowly misses the median limit hands-free, before audio decoding and voice detection are added. With a record
button it has 0.48 s to spare. C3 therefore reports **both** ways of operation. If only the button passes, the first version uses the
button.

**Cost:** about 2 to 3 hours on one T4 (*estimate*), free on Kaggle. No training, no test split, no recordings of people we know.

### C3: rules added while building it, before any measurement

**The Turkish model.** Bitig was trained on the FLEURS train split, so FLEURS would favour it. MediaSpeech
([OpenSLR 108](https://www.openslr.org/108/), CC BY 4.0, media videos) is added as the Turkish counterpart of MLS: every third clip
of the first of two files. The [authors of Bitig](https://huggingface.co/turkish-sa-asr/bitig-large-v1.0) did not train on it; the four clips
that they found in their training audio are left out for every model.

1. Bitig replaces large-v3 if it is demonstrably better on MediaSpeech and not demonstrably worse on FLEURS.
2. Turbo replaces the more accurate of the two only if a loss of more than 1 point is ruled out on both sets.
3. Loops and text for clips without speech are reported next to it. Degraded Turkish FLEURS in C1 still decides at the end.

**The engine.** The slowest language counts, not the average. What an engine saves must not cost more than 10% on the other side
(time or memory). An engine that fails to run is dropped and reported.

**Waiting time.** Recordings are balanced by length as far as FLEURS allows: Turkish has only 4 under 5 s, Polish only 12 over 15 s.
Medians of the three languages are therefore also given by length, and are never pooled.

### C3: what the source code of the engines already shows

| | transformers | CTranslate2 4.9.4 | transcribe.cpp 0.6.0 |
|---|---|---|---|
| Cohere | yes | no | yes |
| Bitig in FP16 | yes | yes, file of its authors | no file; its 8 bit `.bin` file may load |
| Confidence per text | yes | yes | **no**: the field exists, but is not filled for Whisper or Cohere |
| Several requests at once | one at a time | one at a time (ours) | one at a time per model (theirs) |
| Installation with CUDA | PyPI | PyPI | wheel from the GitHub release; the package on PyPI is an empty placeholder |

Without a confidence, transcribe.cpp could not mark uncertain text. If C1 shows that a confidence is useful, this counts against it
even if it is faster.

The 8 bit versions are not part of the first run. They follow only for an engine that passes in FP16.

### C3: the first attempt (23 December 2026) and what changed after it

The first run stopped after 53 minutes at the comparison of Bitig in CTranslate2 with Bitig in transformers. Both read files of the
same repository, so the runs counted as the same model, and the same model had to handle audio over 30 s the same way. CTranslate2
records "not supported" there. The other models passed only because their converted files are in other repositories.

- **Comparison:** the same model may differ in this setting only if neither run contains a recording over 30 s. The recordings
  decide it. One of unknown length counts as long. Beam size and token limit must always match. Reports now name the difference
  and the number of recordings it concerns.
- **Notebook:** the trial also checks that the engines can be compared. Everything that needs the GPU runs before the analysis. A
  late failure costs only its own step, and then the notebook proposes nothing.
- **Reuse:** accuracy of the first attempt is used only if all 17 runs and the three tests without speech are attached and complete.
  Waiting times were not measured in the first attempt.

The rules, the models, the data and the code that transcribes and scores are unchanged.

### What has to happen first

1. The branches of B2 (Cohere) and of the pipeline are merged; C3 needs both.
2. Step 0 is built in its own branch: a table from language to model, one adapter per engine, a confidence per text.
3. The notebook is rehearsed in CI and pinned to a commit, as for B2. Then it runs on Kaggle.

C1 and C2 follow as planned. **The architecture is final only after C1**; C2 looks for failures with real microphones.

## 10. C1 in detail

Status: **measured on 24 December 2026, result in [robustness-result.md](robustness-result.md)**. The rules below were fixed before the run and are unchanged. Where it differs from sections 2, 5 and 9, this section is
valid. Starting point: [engine-comparison.md](engine-comparison.md).

### Questions

1. Does the default model of each language keep its advantage with noise, room, distance and accents?
2. Does each system keep its accuracy there, with voice detection in front?
3. Is a confidence worth keeping, or do checks without it find the same mistakes?
4. How reliably can a wrongly selected language be noticed?
5. Does the complete system write text when nobody speaks?
6. What do the two candidate systems really cost in time and memory?

### Who takes part

| Language | Default | Challenger |
|---|---|---|
| Polish, English | Cohere, in transformers and in transcribe.cpp | large-v3 in CTranslate2 |
| Turkish | Bitig in CTranslate2 | large-v3 in CTranslate2 |

Turbo is out: C3 showed that it is worse in Turkish.

### Data

| Set | Size | Differs from section 2 |
|---|---|---|
| Degraded FLEURS, three languages | all 1,070 utterances in five versions | noise from RIRS_NOISES instead of MUSAN |
| Degraded MediaSpeech, Turkish | the 419 clips of C3; noise at 5 dB, room with noise at 10 dB | **new**, because Bitig was trained on FLEURS |
| AMI, headset and table microphone | the same 1,000 segments, and 200 shorter than a second | |
| EdAcc | 1,000 segments, and 200 shorter than a second | |

Common Voice and AZON are left out for now. Both need an account or accepted terms, which only the project owner can give.

- **Noise:** the 843 point-source noises in [RIRS_NOISES](https://www.openslr.org/28/) come from MUSAN and are in the public domain. The
  archive is 1.3 GB; MUSAN is 10 GB. Noises shorter than 5 s are not used, because repeating them sounds artificial. One utterance has
  the same noise at every level.
- **Rooms:** measured responses only, from the REVERB challenge and from the phone recordings of the Aachen database. First the room is
  drawn, then the position in it, so that a room with many positions does not count more. The noise itself is not reverberated.
- **AMI and EdAcc:** drawn in turn from every speaker, with a fixed seed. Left out: segments over 30 s, marked as not to be scored, or with
  speech that was not transcribed (`<OVERLAP>`, `<FOREIGN>`).
- **Scoring of conversations:** hesitations (uh, um, hmm, mm and similar) are removed from both texts, and "ok" counts as "okay". Whisper
  leaves hesitations out on purpose. This would otherwise measure style.
- **Numbers:** AMI, EdAcc and MediaSpeech spell them out. Every result is repeated without the utterances in which a text contains a digit.
  Both analyses must pass, otherwise the comparison is *not decided*. *Better* counts only if both say so.

### Choosing the models

Six main comparisons: degraded FLEURS in Polish, English and Turkish (each pooled over its five versions), degraded MediaSpeech (pooled), AMI table
microphone, EdAcc. Results are named as in section 5: capped WER, limit 2.0 points, 0.5 percentage points of loops.

- A challenger replaces the default of its language if it is *better* in at least one of the comparisons of that language and *loss ruled out*
  holds in all others. For Polish and English together these are four comparisons, because one model serves both.
- If it is better somewhere and a loss is possible elsewhere, the choice is **open** and is made on the full table.
- Otherwise the default stays. Six comparisons at 99% keep the chance of a false advantage at about 3%.
- Groups for the intervals: the sentence in FLEURS over all its versions, the clip in MediaSpeech, the speaker in AMI and EdAcc. AMI has only 21
  speakers, so its interval is approximate.

### Choosing the system

A is Cohere in transcribe.cpp, B is Cohere in transformers; both have Bitig in CTranslate2.

**Accuracy.** A must not lose more than 2.0 points to B with noise and rooms. Voice detection must not cost more than 0.5 points on clean speech and
2.0 points otherwise.

**Is a confidence useful?** A text is *bad* if more than 30% of its words are wrong. Half of the sentences set the threshold: the confidence may add
false alarms on at most 5% of the good texts. The other half tests it. It is useful if it finds at least 20% more of the bad texts than
the checks alone, with an interval above zero, and adds false alarms on at most 7.5%. With fewer than 20 bad texts the question is *not
decided*. For Cohere it is asked on four sets: FLEURS in Polish and in English, AMI table microphone and EdAcc. It is useful if two of them say so, and
not decided if fewer than two can answer.

**Language check.** Whisper's language detection, limited to our three languages, with Whisper small and with the loaded Bitig. It passes if it
notices at least 95% of the wrong selections and raises a false alarm for at most 2% of clean and 5% of difficult recordings (noise, rooms, EdAcc). Recordings
under one second are left out.

**Text without speech.** At most 2% of the clips, for generated and for recorded sounds separately, through the complete pipeline. 150 noises
and 50 room recordings are drawn.

**Known before the run:** the functional check in CI already ran the voice detection on these 200 recordings. It takes **4 of them for speech**, all
from the 150 noises. The model never receives the other 196, so at most 2.0% can produce text and this rule cannot fail for recorded sounds. That is a
property of the voice detection, not a success of a model. The 95% interval of 4 of 200 reaches 5%, so a rate below 2% is **not shown**
either. C1 tells what the models write for the four clips, and what they would write without voice detection.

| Confidence for Cohere is | Language check | Proposal |
|---|---|---|
| not useful | any | A |
| useful | any | B. Its waiting time is within the limits, and a user is better served by a warning than by 0.7 s |
| not decided | passes | A |
| not decided | fails | B |

The table counts only if A and B both meet the limits for accuracy and time. Otherwise the one that does is proposed.

### Reported, without deciding

Loss against the clean version of the same utterance, by version. Worst accent group with at least 100 words. Segments under one second.
Beginnings lost: utterances whose first three or more words are missing, after the finding on MediaSpeech. Confidence of the right
language in noise.

### Cost

About 4.5 hours on one T4 (*estimated* from the times of C3), free on Kaggle, 8 GB of public data. No training, no test split, no recordings of our own.
