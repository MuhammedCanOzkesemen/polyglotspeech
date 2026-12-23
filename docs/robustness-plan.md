# How do the finalists behave outside clean recordings? Plan for experiment C

Status: **draft, nothing is implemented or measured**. Written on 23 December 2026. The rule and the limits
are fixed before the first measurement. The list of models waits for experiment
B2 (Cohere Transcribe 2, prepared in its own pull request). No training, no test split.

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
| Devices | phone, laptop and headset record **at the same time**, so a difference comes from the device and not from the speaker. A clap marks the start |
| Browser | the headset recording is repeated through the browser with noise suppression, echo cancellation and gain control on and off, because browsers normally switch them on |
| Content per language | 20 newly written sentences with names and numbers; 20 short answers ("tak", "evet", "yes"); 3 minutes of free speech; 10 quiet sentences; 3 minutes of the room without speech |
| Reference text | for free speech a person writes it **before** seeing any model output |
| Result | WER per device, and a list of failures with their cause |

**What it cannot show.** One speaker says nothing about other people, so C2 never ranks the models. In B even 338
utterances left about ±0.6 points of uncertainty.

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

**Limits: median at most 1.5 s, 95th percentile at most 3 s**, for the complete system.

| | Definition |
|---|---|
| Clock starts | when the person stops speaking. With a record button: when the button is pressed. Hands-free: at the last sound, so the wait that detects the end of speech counts |
| Clock stops | when the final text is available to the user |
| Included | transfer, audio decoding, voice detection, model, output checks |
| Reported separately | cold start and queue of the hosting platform; network, because it depends on the user |
| Data | the 50 utterances of B, one at a time, and the result per length: below 5 s, 5 to 15 s, 15 to 30 s |
| Hardware | one T4 for the decision, the demo GPU for information |

**The limit is tighter than it looks.** B measured the model alone:

| Model alone, one T4 | Median | 95th percentile | Left for everything else (median) |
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

An engine passes if the upper end of the 95% interval of its WER difference to the reference is below +0.5 points on
each of the four clean sets, and if it adds no loops. Text without speech is compared as well.

## 5. The rule

For each finalist, with the fastest engine that passed:

1. **Latency is a condition.** A model that misses a limit of section 4 cannot be chosen for that way of use.
2. **Accuracy decides among the rest**, by five main comparisons fixed here: degraded FLEURS in Polish, in English and in
   Turkish (each pooled over its five versions), AMI table microphone, and EdAcc. Because there are five, each uses
   a 99% interval. A model that is demonstrably better in at least one and worse in none is proposed.
3. **If they contradict each other, or show no difference**, B's result stands: large-v3 is the more accurate one.
   If neither model is ahead anywhere, people weigh cost against the small lead of large-v3.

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
| C3 | 1 to 1.5 h |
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
| Cohere Transcribe 2 in C | follows B2 |
| Live text while speaking | not in the first version |
| Access to AZON through BIGOS | check the terms first; the owner accepts them personally |
| Interval for "worse" in section 5 | 99% for claiming an advantage, but 95% for noticing a loss. A 99% interval is wider, so it would overlook real losses more easily |
| `whisper.cpp` as a fourth engine in C3 | add it, so that the later [C++ engine](contributions-plan.md#5-c-speech-engine) does not need a second set of accuracy tests |
