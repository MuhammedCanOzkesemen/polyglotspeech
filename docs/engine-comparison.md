# Engines, waiting time and the Turkish model: result of experiment C3

Measured on 23 and 24 December 2026 on one Kaggle T4. Validation data only, no training. Rules:
[robustness-plan.md, section 9](robustness-plan.md#9-changes-after-b2). Data:
[results/engine-comparison-c847e89c13c9](../results/engine-comparison-c847e89c13c9). Every WER below was recomputed from the
stored texts with a separate program (17 runs, no difference).

## 1. In short

| Question | Answer |
|---|---|
| Turkish model | **Bitig Large 1.0**: better than large-v3 on both Turkish sets. Provisional until C1 |
| Do the engines keep the accuracy? | Yes. The largest difference to transformers is 0.11 points |
| Fastest | transcribe.cpp for Cohere, CTranslate2 for Whisper models |
| Within the time limits? | Every system, with a record button |
| What the fast engine for Cohere cannot do | It reports **no confidence**, and its maintainer [does not plan to](https://github.com/handy-computer/transcribe.cpp/issues/164) |
| Proposal of the rule | transcribe.cpp for everything. **It cannot be carried out as it stands**: it was measured with large-v3 in Turkish, and there is no FP16 file of Bitig for this engine |

## 2. Accuracy

WER in %, difference to large-v3 in points with its 95% interval:

| Turkish | FLEURS | | MediaSpeech | |
|---|---|---|---|---|
| large-v3 | 7.29 | | 17.75 | |
| large-v3-turbo | 7.64 | +0.35 (-0.22 to +0.94) | 20.08 | +2.33 (+0.20 to +4.47), **worse** |
| Bitig | 5.90 | -1.39 (-2.22 to -0.62), **better** | 14.69 | -3.06 (-4.55 to -1.69), **better** |

Bitig was trained on FLEURS train, so MediaSpeech is the independent evidence. Cohere keeps its B2 result in transcribe.cpp: Polish FLEURS
2.75, MLS 3.41, English FLEURS 4.05. A loss above 0.5 points is ruled out for all eight pairs of model and engine.

**Speech that disappears without a sign.** Deletions are the largest part of the errors on MediaSpeech for large-v3 and turbo. The clips
often begin in the middle of a sentence, and in the worst ones the model leaves out everything up to the next sentence and writes only
that one, fluently. All three Whisper models do it, Bitig least: 9 of 419 clips have a WER above 60%, against 21 (large-v3) and 34 (turbo).
A user who presses the button a moment late would lose words in the same way. Whether Cohere does it is unknown.
This was read from the texts; nobody listened to the clips.

## 3. Waiting time

Recording in, checked text out, all models loaded. One user, seconds:

| System | Polish p50 / p95 | English | Turkish | Whole GPU |
|---|---|---|---|---|
| transformers (Cohere, large-v3) | 0.96 / 2.19 | 0.76 / 1.53 | 1.47 / 2.08 | 8.48 GB |
| transcribe.cpp (Cohere, large-v3) | **0.18 / 0.40** | **0.17 / 0.32** | 0.93 / 1.26 | 7.99 GB |
| transformers + CTranslate2 (Cohere; large-v3) | 0.93 / 2.16 | 0.74 / 1.50 | **0.84 / 1.12** | 8.26 GB |

- Hands-free operation adds 0.5 s. Only large-v3 in transformers then misses the median limit.
- With 4 users at once the medians are 4.0 to 4.7 s in transformers, 1.5 to 2.1 s in transcribe.cpp and 3.6 to 3.8 s in the mixed
  system. One model works at a time, so a slow model for one language delays the others.
- transformers computes a confidence here, transcribe.cpp does not. For Cohere this is no visible handicap: B2 measured 1.02 s without it.
- Memory and time of **Cohere in transcribe.cpp with Bitig in CTranslate2** were not measured. The table suggests about 0.2 s, 0.2 s
  and 0.8 s (*estimated*, one user). C1 measures it.

## 4. Three risks

### Wrong language selected

50 recordings per direction:

| Selected, spoken | Existing warnings | Text with letters outside the Latin alphabet | Lowest confidence, right language | Highest, wrong language |
|---|---|---|---|---|
| Polish (Cohere), Turkish | 3 of 50 | **15 of 50** (Japanese) | 0.907 | 0.790 |
| Turkish (large-v3), Polish | 8 of 50 | 0 of 50 | 0.772 | 0.853 |

- The report prints "100%" for both. The second value is 99.88%, rounded: **the two groups overlap** in Turkish. The three wrong clips with the
  highest confidence are "İzlediğiniz için teşekkürler." and similar phrases, and a loop.
- Letters of another alphabet are a certain sign of failure, cost nothing and work in every engine. They find under a third of the cases.
- A confidence threshold looks very good here, but on clean read speech only. Noise lowers the confidence too. C1 measures both together.
- Neither shows **which** language was spoken. Whisper's own language detection does, for every engine. C1 measures it.
- English was not tested, neither as the selected nor as the spoken language.

### Text for audio without speech

Raw models, 57 generated clips, Turkish: every model writes text for all 57. Bitig invents most (189 words; large-v3 129, turbo 143), mostly
"İzlediğiniz için teşekkür ederim." This is the longest of the usual phrases, not a new kind of failure.

- The complete system puts voice detection in front, so these numbers are **not** those of the product. C3 did not measure the product. C1 does,
  with recorded noise as well.
- A confidence does not solve this: the same phrases received 0.85, 0.83 and 0.66 above.

### Confidence

It is one number per text. C3 shows that it separates languages. It does **not** show that a low value means a wrong text in the right
language, which is what a user would take it for. C1 answers that before an engine is chosen for or against it.

## 5. Which architecture?

| | A: Cohere in transcribe.cpp, Bitig in CTranslate2 | B: Cohere in transformers, Bitig in CTranslate2 |
|---|---|---|
| Polish, English, one user | about 0.2 s | about 0.9 and 0.7 s |
| 4 users | better | 3.6 to 3.8 s |
| Confidence | Turkish only | all languages |
| Dependencies | a young engine; CUDA package only on its GitHub release page | PyTorch, already used |
| Main memory | lower, not measured | 10.1 GB |

**A is the first candidate and B is the fallback.** Both meet the limits, and the plan says that latency is a limit and not a goal. So the
speed of A alone does not decide. A is chosen if C1 shows one of these:

1. a confidence adds little to checks that work without it (alphabet, language detection, word rate, repetition), or
2. A keeps a language check that is about as good, at an acceptable cost in time.

Otherwise B is chosen, or the confidence is added to transcribe.cpp. Its maintainer accepts a well designed contribution for all models. That
is work of its own and no reason to wait.

**Rejected:** transcribe.cpp for everything (no Bitig in FP16), transformers for everything (slowest, misses the hands-free limit in Turkish),
turbo in Turkish (worse on MediaSpeech).

## 6. Limits

- Two sessions: accuracy from the first attempt (`fd9fb64`), waiting time from the second (`c847e89`). The code that transcribes and scores is
  identical, and no waiting time is compared across sessions.
- Turkish has only 4 recordings under 5 s, so short Turkish answers are practically unmeasured.
- Clean, read or broadcast speech. Nothing here says how the system behaves in a noisy room.
