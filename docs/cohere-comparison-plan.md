# Cohere Transcribe 2 for Polish and English? Plan for experiment B2

Status: **run on 23 December 2026, result in [section 8](#8-result)**. Sections 1 to 7 are the plan as it stood before the
run. Measurements and rule were fixed on 22 December 2026, before any
result of B or B2. On 23 December, after B, its two finalists were filled in and the memory of a complete
system became a measurement instead of a sum ([section 4](#4-memory-of-the-complete-system)); the rule is
unchanged. Nothing is trained and no test split is used.

## 1. Question

Should Polish and English be transcribed by Cohere Transcribe 2, while Turkish stays with Whisper?

B chooses among Whisper models. Cohere Transcribe 2 appeared on 4 December 2026 and reports a lower
Polish error rate than Whisper large-v3, but it **does not support Turkish**. So it cannot replace
Whisper; it can only be added to it. B2 therefore compares two systems:

| System | Polish, English | Turkish |
|---|---|---|
| Whisper only | Whisper finalist | Whisper finalist |
| Routed | Cohere Transcribe 2 | the same Whisper finalist |

| Model | Parameters | Licence | Revision |
|---|---|---|---|
| `CohereLabs/cohere-transcribe-2.0` | about 2.15 B | Apache 2.0, no access request | `e7a14c47621a` |

The finalists come from B ([result](model-comparison-plan.md#8-result)). Both go on to experiment C:

| Finalist | Why | Polish FLEURS | Polish MLS | English |
|---|---|---|---|---|
| large-v3 | most accurate | 5.12% | 5.08% | 4.79% |
| large-v3-turbo | most efficient | 5.51% | 5.67% | 5.30% |

## 2. Same conditions as B

| | |
|---|---|
| Data | FLEURS validation (Polish, English), MLS dev, Polish with competing talkers at 5 dB, 57 clips without speech |
| Scoring | same normaliser, WER, paired bootstrap and failure counts |
| Decoding | greedy, at most 440 new tokens, language given |
| Hardware | one T4, FP16, batches of 16; speed also one utterance at a time |
| Session | the finalists are measured **again** next to Cohere, so versions and GPU are identical |

Turkish is not measured again: both systems use the same model for it.

**What cannot be the same**, because it belongs to the model:

- **Long audio.** Whisper moves a 30 s window; Cohere's own code cuts audio over 35 s at quiet points.
  Few utterances in these sets are that long.
- **Padding.** Whisper always computes 30 s; Cohere computes the length of the utterance. This is a real
  advantage for short utterances and counts as such.
- **Style.** Cohere is used in its default mode, "verbatim". The normaliser does not unify digits and
  number words, so a model that writes "15" where the reference says "fifteen" gets errors for style.
  The report shows how many errors involve digits, for both models.

**FP16 check.** The published weights are BF16, which a T4 cannot compute natively. FP16 has a smaller
range, and nobody publishes results for it. Polish FLEURS is therefore also run in FP32. If the WER
differs by more than 0.2 points, the FP16 results of Cohere are not used.

## 3. The rule

The same function as in B (`polyglotspeech.eval.selection`), applied to the two systems, once per
finalist:

1. **Accuracy, Polish first.** The routed system wins if it is demonstrably better on at least one
   Polish set and worse on none, unless it loses more in English than it gains on clean Polish speech.
   The reverse holds for Whisper only.
2. **Cost.** The routed system keeps two models loaded, so it needs more memory and **can only win
   on accuracy**. Whisper only is proposed on cost if it is not slower either and the intervals rule out
   a loss of more than 1 point on clean speech and 2 points with babble.
3. **Otherwise the choice stays open.**

The Turkish difference enters the rule as exactly zero. The rule proposes; people decide.

## 4. Memory of the complete system

Adding the two peaks only estimates what the routed system needs, because one model computes at a time.
So each of the four systems (either finalist, alone or with Cohere) runs in a process of its own:

1. all its models are loaded and **stay loaded**, as in a running service;
2. the 16 longest validation utterances of Polish, English and Turkish are transcribed one at a time, each by
   the model responsible for the language.

| Recorded | Meaning |
|---|---|
| allocated | peak of the tensors. Same definition as in B, so **the rule uses this value** |
| reserved | what PyTorch took from the GPU for them |
| whole GPU | everything in use on the device after the work, CUDA context included. **This decides which GPU is large enough** |
| main memory | peak of the process, loading included |

- From B: large-v3 alone needs 3.37 GB, turbo 1.69 GB (allocated). Cohere has about 2.15 billion parameters, so
  its weights alone take about 4.3 GB in FP16 (*calculated, not measured*).
- The memory is measured first, directly after a short trial of Cohere. If two models do not fit on
  a T4 together, the notebook stops within minutes. That is then a result, not a mistake.
- Batches of 16 are measured per model only. Offline work can load one model after the other, so it needs
  the larger of the two, not both.
- One request at a time is assumed. Parallel requests would need more memory for every system.

## 5. What people review before deciding

| Result | Why |
|---|---|
| Size of the gain | A second model family means two code paths, two licences and two sets of failures. A demonstrated gain can still be too small for that |
| Text invented without speech | Cohere reports none on its own benchmark. Our 57 clips check this independently. Both finalists wrote something for all 57 ([why](hallucination-plan.md)); the table shows words and any output |
| Speech with babble | Cohere claims robustness to noise; ours is one condition, C adds more |
| Speed, and memory of the complete system, on a T4 | The demo will run on another GPU, so this is an indication |
| Serving | faster-whisper and CTranslate2 do not support this model. A CPU version would need another runtime |
| Fine-tuning | our LoRA code is written for Whisper |

If Cohere is proposed, it goes to C together with both Whisper finalists. The final decision follows
accuracy, noise, real microphones and latency, in that order of evidence and not from B2 alone.

## 6. Limits

- Validation data chooses the model, so the winner's numbers are slightly optimistic.
- All sets are read speech, and MLS dev has 4 speakers.
- Either model may have seen the public texts or recordings in training. This cannot be checked, and a
  model published in 2026 had more opportunity. Own recordings in C are the best protection.
- The finalists are chosen on the same data that B2 uses. This favours Whisper slightly.
- Two comparisons on four sets: one isolated result is weak evidence.

## 7. Running it

[notebooks/cohere_comparison.ipynb](../notebooks/cohere_comparison.ipynb). B's finalists and
their Polish FLEURS WER are filled in; they must reproduce it within 0.2 points, or a check fails.
`tests/test_cohere_notebook.py` rehearses the whole notebook in CI with B's stored results instead of a GPU.

Kaggle: GPU T4 x2 (one is used), Internet on, no secret, *Save Version → Save & Run All*. Expected
duration 1.5 to 2.5 hours (*estimate*; Cohere has not been timed on a T4). Cohere runs first on 16
utterances, so a loading, memory or precision problem shows within minutes. The report is
`cohere-comparison-report.zip`.

## 8. Result

Run on 23 December 2026 with code commit `4bc1009`, on one T4. All mechanical checks passed. Raw data:
[results/cohere-comparison-4bc1009d719e](../results/cohere-comparison-4bc1009d719e).

| WER in % | Polish FLEURS | Polish MLS | Polish, babble 5 dB | English |
|---|---|---|---|---|
| **Cohere Transcribe 2** | **2.76** | **3.39** | **9.82** | **4.08** |
| large-v3 | 5.12 | 5.08 | 30.02 | 4.79 |
| large-v3-turbo | 5.51 | 5.67 | 30.42 | 5.30 |

| Cohere minus | Polish FLEURS | Polish MLS | Polish, babble | English |
|---|---|---|---|---|
| large-v3 | -2.36 (-3.12 to -1.65) | -1.69 (-2.04 to -1.37) | -20.20 (-28.96 to -15.00) | -0.70 (-1.24 to -0.19) |
| large-v3-turbo | -2.75 (-3.49 to -2.06) | -2.28 (-3.14 to -1.66) | -20.60 (-22.73 to -18.48) | -1.22 (-1.77 to -0.69) |

| One **Polish** utterance at a time, model alone | median | 95th percentile |
|---|---|---|
| Cohere Transcribe 2 | 1.02 s | 1.73 s |
| large-v3 | 1.32 s | 2.34 s |
| large-v3-turbo | 0.41 s | 0.58 s |

English and Turkish latency were not measured. Turkish text needs more tokens per word, so these times must not be used for it.

| Complete system, all models loaded | Whole GPU in use | Main memory, peak |
|---|---|---|
| only large-v3-turbo | 2.04 GB | 2.8 GB |
| only large-v3 | 3.86 GB | 4.8 GB |
| Cohere and large-v3-turbo | 6.79 GB | 9.8 GB |
| Cohere and large-v3 | 8.40 GB | 9.8 GB |

| Clips without speech, any output | Polish | English |
|---|---|---|
| Cohere Transcribe 2 | **1 of 57** | **0 of 57** |
| large-v3, large-v3-turbo | 57 of 57 | 57 of 57 |

**The rule proposes Cohere for Polish and English next to either finalist, by accuracy.**

### How firm is it?

The WER, the differences and their intervals were calculated a second time with a separately written normaliser, edit distance and
bootstrap. Every utterance has the same error count, and the intervals agree within the random error of the method.
The main statements are recomputed in CI by `tests/test_cohere_comparison_result.py`. Checks made **after** seeing the result:

- **The Polish gain is solid.** It holds in all three sets, for each of the four MLS speakers, and without the utterance that
  differs most. Whisper wrote exactly the same text as in B.
- **"20 points better with babble" overstates it slightly.** One loop of large-v3 inflates the number. With capped WER the gain is
  16.4 points over large-v3 and 20.3 over turbo. It remains very large.
- **The English gain is real but small**, 0.2 to 1.2 points over large-v3. It would not justify a second model alone. It costs nothing
  extra once Cohere is loaded for Polish.
- **FP16 is safe:** 2.76% against 2.73% in FP32.
- **Digits do not explain the difference:** 27 and 28 errors involve digits in Polish FLEURS, 45 and 47 in English.

### What it does not show

- **Whether Cohere knew the texts.** FLEURS and MLS are public, and the makers do not list their training data. Where both Whisper models
  agree on something other than the reference, Cohere writes the same as Whisper for 174 of 230 words in English, but only for 54 of
  119 in Polish FLEURS. This is no sign of reciting, and no proof of the opposite either. The own recordings of C2 are the only clean check.
- **Other noise.** Babble at 5 dB is one condition, mixed artificially, in Polish only. Nothing was measured in noise in English or Turkish.
- **Real microphones, spontaneous speech, accents.** All data is read speech.
- **Turkish.** Cohere does not support it.

## 9. What does it mean for the architecture?

Status: **accepted on 23 December 2026 as the plan for C3 and C1; the final architecture is decided after C1**. Cohere is the preferred candidate for
Polish and English. Turkish is compared between large-v3, turbo and Bitig.

| System | Polish | English | Turkish | GPU | For | Against |
|---|---|---|---|---|---|---|
| Only turbo | 5.51 | 5.30 | 7.64 | 2.0 GB | simplest and fastest | weakest in Polish, 30% WER with babble |
| Only large-v3 | 5.12 | 4.79 | 7.30 | 3.9 GB | one model, every tool supports it | no answer to babble; too slow hands-free in Polish (calculated) |
| **Cohere and turbo** | **2.76** | **4.08** | 7.64 | 6.8 GB | smallest system with Cohere | second model |
| **Cohere and large-v3** | **2.76** | **4.08** | 7.30 | 8.4 GB | best measured WER everywhere | second model, 1.6 GB more than with turbo |

(WER on FLEURS validation.)

**Proposal: Cohere for Polish and English goes to experiment C. The Turkish model stays open.**

1. **Cohere earns the second model.** A third (MLS) to almost half (FLEURS) of the Polish errors disappear, two thirds with babble, and invented text without speech
   almost vanishes. It is also faster than large-v3.
2. **Large-v3 for Turkish is not shown yet.** Its lead over turbo is 0.35 points (-0.23 to +0.94): *inconclusive*. In Polish it is
   three times as slow as turbo, and it needs 1.6 GB more. Turkish latency and Turkish speech in noise have not been measured.
3. **A third candidate for Turkish costs no additional maintenance.** [Bitig Large 1.0](https://huggingface.co/turkish-sa-asr/bitig-large-v1.0)
   (Apache 2.0) is large-v3 trained further on Turkish, so our Whisper code can load it. Its author reports 5.94% against 7.48% on the same
   FLEURS validation split and 19.3% against 25.8% for a simulated distant microphone, but no gain on parliament speech. Not checked by us; it
   was trained on the FLEURS and Common Voice training parts, and it is the work of one person. It would *replace* large-v3, not join it.
4. **No single model does everything as well.** Cohere has no Turkish. Its small version (450 M) reaches 5.44% in Polish by the
   makers' numbers, worse than large-v3 (4.49%). Qwen3-ASR covers all three languages but has 12.04% in Polish in the same table.

### The price of two model families

| Cost | Consequence |
|---|---|
| GPU memory 2.2 times that of large-v3 alone | fits a T4; a card with 8 GB is not enough |
| Two code paths and two sets of failures | both sit behind one `Transcriber` interface, but every engine, update and robustness test is needed twice |
| Cohere takes **no prompt and no word list** (model card) | the simple baseline "names as a prompt" exists only for Turkish; name correction must work on the finished text |
| Two different scales of confidence | the reliability layer needs its own calibration per model |
| faster-whisper does not support Cohere | see the [C3 plan](robustness-plan.md#9-changes-after-b2): one engine that runs both |
| A wrong language setting | Cohere cannot write Turkish at all; whether our output checks notice it is unknown and measured in C3 |
| The LoRA code is written for Whisper | acceptable: Polish needed training most, and Cohere removes that need for now |

**Way back:** the language decides the model in one table. If Cohere fails in C, Polish and English return to the Whisper model that is
already loaded for Turkish, without another change. (This does not hold with Bitig, which is trained for Turkish only.)

## References

- [Model card](https://huggingface.co/CohereLabs/cohere-transcribe-2.0): languages, licence, limits and
  Cohere's own measurements, read on 22 December 2026.
- [transformers documentation](https://huggingface.co/docs/transformers/main/en/model_doc/cohere_asr_v2)
  and source code of version 5.27.1.
