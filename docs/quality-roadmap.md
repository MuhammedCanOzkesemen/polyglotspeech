# Quality roadmap: from Whisper-small to a system people can rely on

Status: section 0 is the current state. Sections 1 to 8 were written on 22 December 2026 (project day 4) and show the plan of that day.
Numbers marked *estimate* have not been measured.

## 0. State on 25 December 2026, and what comes next

**System B is chosen:** Cohere Transcribe 2 for Polish and English in transformers, Bitig large for Turkish in CTranslate2, and voice detection as a gate
that only decides whether somebody speaks. The targets of section 3 belong to Whisper; sections 1 to 8 are kept as they were planned.

| Work | State | Result |
|---|---|---|
| A, B, B2: which model? | done | [models](model-comparison-plan.md#8-result), [Cohere](cohere-comparison-plan.md#8-result) |
| C1: noise, rooms, accents | done | [robustness-result.md](robustness-result.md) |
| C3: engines and waiting time | done | [engine-comparison.md](engine-comparison.md) |
| C1b, D: voice detection | done; the gate was chosen | [voice-detection.md](voice-detection.md) |
| C2: own microphones | first trial done: 4 recordings of 2 Turkish sentences by one speaker. No accuracy can be derived from it | [microphone-test.md](microphone-test.md) |
| Short answers ("yes", "nie", "evet") | [#21](https://github.com/MuhammedCanOzkesemen/polyglotspeech/pull/21), waits for the trial | speech from 0.1 s, always with a warning |
| First product: a page with a microphone button | [#22](https://github.com/MuhammedCanOzkesemen/polyglotspeech/pull/22), waits for the trial | ran in CI with real models in Turkish and Polish |
| E1, E2, E3: fine-tuning | stopped or postponed | no need shown so far |

**Next, in this order:**

1. **Try the product by voice** in a free, private codespace: [codespaces-plan.md](codespaces-plan.md). Needs approval before it starts.
2. Merge #21 and #22 if the trial succeeds.
3. Bring README and ARCHITECTURE.md up to date: both still describe Whisper-small.
4. **Final test, once** (G). The rule, the data and the system are written down before it runs. Needs approval.
5. **Find doubtful words** (contribution 1): the mean confidence of a text hides one wrong word. In clean speech of C1, 293 of 297 texts with exactly
   one wrong word had a confidence of at least 0.90. The least certain word is compared with the mean on validation data.
6. Public demo: ZeroGPU is possible from 2 January 2027 at the earliest, and its rules are checked again first.
7. After that: names, language analysis, and a faster engine for processors.

**Known risks:** 19 instead of 4 of 257 sounds without speech reach the model with the rule for short answers; a "nie" was once written as "Tak.". A short
answer must therefore never start an action without a confirmation.

## 1. Conclusion

**The base model is the largest lever, not the fine-tuning.** Published results for the same
architecture show that a larger Whisper roughly halves the error rate in Polish; E1 gained 1.1
points at best. So the next experiment should be an evaluation of larger pretrained models. E2 and
E3 on Whisper-small should wait for its result.

- The requested targets are realistic **with a larger model** and not with Whisper-small.
- WER on read speech does not show how the system behaves with a real microphone, noise or silence.
  That needs its own measurements and its own targets (section 5).
- Three candidates (medium, large-v3, large-v3-turbo) are judged by the same rule; none is preferred
  beforehand.

## 2. Where we are

| | FLEURS validation | MLS dev |
|---|---|---|
| Polish, Whisper-small | 17.27% | 14.65% |
| Polish, E1 | 16.16% (inconclusive) | 17.25% (worse) |
| English, Whisper-small | 7.00% | |
| Turkish, Whisper-small | 16.06% | |

**Missing:** any measurement with noise, silence, real microphones, spontaneous speech or accents; a
comparison of model sizes; voice activity detection; protection against hallucinations; a serving
path; a demo.

## 3. Are the targets realistic?

Published WER (Radford et al., 2022, tables 10 and 13), **test** splits and OpenAI's normaliser:

| Model | FLEURS pl | MLS pl | FLEURS en | FLEURS tr |
|---|---|---|---|---|
| small | 14.7 | 11.2 | 6.1 | 15.9 |
| medium | 8.0 | 6.5 | 4.4 | 10.4 |
| large-v2 | 5.4 | 5.0 | 4.2 | 8.4 |

Our Whisper-small numbers are 1.0 to 1.3 times the published ones (other split, other normaliser).
Applying that ratio per column gives a rough expectation for our own measurement:

| | Requested | medium (*estimate*) | large-v2 class (*estimate*) | Proposed target |
|---|---|---|---|---|
| Polish FLEURS | 10-12% | 9.4% | 6.3% | **8% or lower** |
| Polish MLS | 10-12% | 8.5% | 6.5% | **8% or lower** |
| English FLEURS | 5-7% | 5.0% | 4.8% | **5.5% or lower** |
| Turkish FLEURS | 10-12% | 10.5% | 8.5% | **10% or lower** |

- **With Whisper-small** the requested 12% needs 31% fewer errors on Polish FLEURS, 25% fewer in
  Turkish and 18% fewer on MLS; 10% needs 32% to 42% fewer. E1 reached 6% on FLEURS and went the
  wrong way on MLS. LoRA on a few thousand utterances is unlikely to close that gap.
- The paper has no turbo column. OpenAI describes its loss compared with large-v3 as minor; for our
  languages it has to be measured.
- **Precision:** the 95% interval of one Polish WER on 338 utterances is about ±1.8 points. A target
  counts as met when the point estimate is below it; the interval is always reported.
- The proposed targets are confirmed or corrected once, after the model comparison and before any
  further training. **Measured in B:** both finalists meet all four (large-v3: 5.1%, 5.1%, 4.8% and 7.3%).

## 4. Models

| | small | medium | large-v3 | large-v3-turbo |
|---|---|---|---|---|
| Parameters | 242 M | 764 M | 1,543 M | 809 M |
| Layers, encoder / decoder | 12 / 12 | 24 / 24 | 32 / 32 | 32 / 4 |
| Weights in FP16 | 0.5 GB | 1.5 GB | 3.1 GB | 1.6 GB |
| Licence | Apache 2.0 | Apache 2.0 | Apache 2.0 | MIT |
| T4, batch 16, time per hour of audio | 45 s (measured) | 2-3 min (*estimate*) | 4-6 min (*estimate*) | 1.5-3 min (*estimate*) |
| Cost on Kaggle | free | free | free | free |

Turbo keeps the large encoder and has a very small decoder, which should make it fast. How much
accuracy that costs in Polish and Turkish is not published and is measured in B. Reports that large-v3 hallucinates more than large-v2 exist, but the source is a
competing vendor; experiment B measures it.

Considered, and not first choice:

| Model | Reason |
|---|---|
| `nvidia/parakeet-tdt-0.6b-v3` (CC BY 4.0) | strong in Polish (7.31% FLEURS, 7.28% MLS in its model card), but no Turkish, and it needs another framework |
| `Qwen/Qwen3-ASR-1.7B` (Apache 2.0) | supports all three languages, but 12.04% in Polish FLEURS against 4.49% for large-v3 in the table of Cohere's model card |
| `CohereLabs/cohere-transcribe-2.0` (Apache 2.0) | published on 4 December 2026 with a lower Polish error rate than large-v3; no Turkish, so it can only be added to Whisper: [measured in B2](cohere-comparison-plan.md#8-result) |
| `NVIDIA-Nemotron-3.5-Transcribe-30B` | 34 billion parameters; does not fit the free hardware |

Staying with Whisper keeps the whole pipeline (evaluation, LoRA, merging) usable.

## 5. Experiments in order of priority

GPU times are *estimates* for one Kaggle T4. All selection uses validation or dev data.

| | Experiment | Question | GPU time | Decision |
|---|---|---|---|---|
| **A** | E1 diagnosis ([done](e1-diagnosis-plan.md)) | Do gain and loss come together? No: at 25% adapter strength there is a gain and no demonstrated loss | 0.5 h | how carefully to fine-tune later |
| **B** | medium, large-v3 and turbo: accuracy in PL, EN and TR, robustness, speed, memory ([done](model-comparison-plan.md#8-result)) | Which model? large-v3 by accuracy; turbo stays as the efficient finalist | 1.5-2 h | base model; targets fixed |
| **B2** | Cohere Transcribe 2 against the finalists of B, in PL and EN ([done](cohere-comparison-plan.md#8-result)) | Is a second model for Polish and English worth it, in accuracy and in memory? Yes by the rule: 2.4 points better in Polish, two thirds fewer errors with babble, 2.2 times the memory | 1.5-2.5 h | whether Cohere joins C |
| **C** | Robustness of the most accurate **and** the most efficient model of B, and of Cohere if B2 proposes it | Noise, silence, accents | 1-1.5 h per model | final model; what the system must guard against |
| **D** | VAD and decoding: at most 3 configurations | Fewer hallucinations without lost words? | 1-1.5 h | serving configuration |
| **E** | INT8 on CPU | How much accuracy does it cost? | 0 h (CPU, 1-2 h) | offer a CPU version or not |
| **F** | E3 on the chosen model (**postponed**) | Does Polish still improve? | 4-7 h | reconsidered after B and C |
| **G** | Final test, once | The published numbers | 0.5-1 h | none, report only |

Total: about 11 to 19 GPU hours including F, B2 and up to three models in C. Kaggle shows the remaining weekly quota on the notebook page.

**What A means for F:** E1 moved too far from the base model. If B selects another model, E1's weights are
not used further, but F should use a lower learning rate and treat adapter strength as an option that is
fixed beforehand.

### B. Model comparison
Same data, normaliser, greedy decoding and paired bootstrap as day 4, plus Polish with competing
talkers, audio without speech, latency and memory. One rule, fixed beforehand, applies to every
candidate: Polish accuracy first, losses in English and Turkish count against it, and cost decides
only between models without a demonstrated difference. An earlier draft of this section preferred
turbo unless another model was clearly better; that head start was removed. Measurements, rule and
limits: [model-comparison-plan.md](model-comparison-plan.md).

**If the choice stays open** (decided on 22 December 2026): the most efficient model is only a
*provisional* candidate. It goes to C together with the most accurate one, and the final decision follows
accuracy, noise, real microphones and latency. Quality comes first; some more latency is acceptable.

### B2. Cohere Transcribe 2
Runs after B with the same data, normaliser, decoding and statistics. Because Turkish stays with Whisper,
Cohere would be a second model in memory and can win on accuracy only. The memory of each complete system is
measured with all its models loaded. Measurements, rule and limits:
[cohere-comparison-plan.md](cohere-comparison-plan.md).

### C. Robustness
Three parts: engine and end-to-end latency (at most 1.5 s median and 3 s at the 95th percentile), an automatic
test under difficult conditions, and a pilot with our own microphones. Data, rule, privacy, cost and limits are in
[robustness-plan.md](robustness-plan.md), which replaces the short entry in the table above.

**A gap that remains:** no large spontaneous Polish set with a suitable licence was found.
On the Polish ASR leaderboard the median WER was 14% for read and 31% for conversational speech, so
conversation will be clearly worse than the targets in section 3, and the README must say so.

### D. Hallucinations, loops, silence and missing text
Findings from B, settings and acceptance limits: [hallucination-plan.md](hallucination-plan.md).

| Problem | Measure |
|---|---|
| Text invented in silence or noise | Silero VAD (MIT) before the model; no speech means no transcription |
| Repetition loops | detect them (`eval/errors.py`), then retry once with temperature fallback; if it persists, show the text with a warning |
| Lost beginnings or endings | 300 ms padding around detected speech; measure the deletion rate |
| Long recordings | cut at pauses, no conditioning on earlier text |

VAD is not free: published tests report that Silero takes part of pure noise for speech and can
remove whispered speech. It is therefore judged on **both** sides: fewer false outputs and no
`worse` WER. The three configurations are: no protection, VAD with cuts at pauses, and both plus output checks. Beam
search is not among them, because B showed no failure that it would address. Denoising is not planned:
it often removes information that Whisper uses, and C shows whether there is a need.

### E. CPU INT8
faster-whisper / CTranslate2 (MIT), measured on Kaggle's CPU and never on the Windows machine,
because its unsigned libraries would probably be blocked. Accept INT8 if the upper end of the 95%
interval of the WER difference is below +0.5 points. Published reference: small in INT8 needs 1m42s for 13
minutes of audio on a fast 8-thread desktop CPU. Any of the larger models is probably too slow for live use on 2 free cores.

### F. Fine-tuning, only where it is needed
Postponed by decision of 22 December 2026. The table records the options for later.

| Option | Assessment |
|---|---|
| E2: lower learning rate, FLEURS only | postponed: A shows that a milder change can work, but on Whisper-small it stays far from the target, and the data is narrow |
| E3 on Whisper-small | not recommended if B confirms section 3: it improves a model we would not use |
| **E3 on the chosen model: FLEURS + VoxPopuli, learning rate 1e-4 or lower, adapter strength chosen on validation** | recommended if Polish misses its target or C shows a specific weakness |
| Noise augmentation (MUSAN, RIRS) during training | add to E3 only if C shows a large loss in noise |
| Full fine-tuning | not on a T4: memory, and more forgetting |

**Turkish and English:** B is expected to deliver most of the improvement. If Turkish misses 10%,
Common Voice Turkish is the first candidate (CC0, 135 h, 1,816 speakers in release 25.0; no
re-hosting, no re-identification). English needs no training.

Success criteria for F: FLEURS `better`; a loss of 1 point or more ruled out on MLS dev and on the other two languages; no
decoding loops. "Not worse" alone is no proof ([limits](robustness-plan.md#5-the-rule)).

### H. Own contributions
A layer that marks uncertain words, correction of names checked against the audio, and a C++ engine, in this order. Targets, sample sizes,
cost and stop rules: [contributions-plan.md](contributions-plan.md).

## 6. Architecture of the demo

```text
Browser (microphone or file, at most 60 s)
  -> checks: size, type, real decoding, duration
  -> 16 kHz mono -> Silero VAD --no speech--> "No speech detected"
  -> Whisper model chosen in B, on ZeroGPU (language chosen by the user, or detected)
  -> checks: loop, words per second, empty output --suspicious--> visible warning
  -> text; audio and transcript are deleted
```

| Topic | Decision |
|---|---|
| Hosting | Hugging Face **ZeroGPU**, free for up to 2 Spaces, Gradio only |
| **Earliest date** | **2 January 2027**: free hosting requires an account older than 30 days, and ours was created on 2 December 2026 |
| Why not a free CPU Space | Hugging Face now requires a paid plan for new Gradio or Docker Spaces on CPU |
| Visitor limits | 2 GPU minutes per day without login, 5 with a free account: enough for many short clips, stated on the page |
| Fallback | a Docker image and a notebook for local use, and a recorded video |
| Privacy | no storage and no logging of audio or text; Gradio's temporary files are deleted after each request, and a test proves it; a short notice before recording |
| Security | input limits, pinned revisions, safetensors only, no secrets in the Space, a queue with a limit |

The FastAPI service in ARCHITECTURE.md shares the same core module. It is demonstrated with Docker, not
hosted, which avoids a paid service.

## 7. Risks

| Risk | Response |
|---|---|
| Our numbers differ from the published ones | B measures them before anything depends on them |
| The chosen model hallucinates in silence | C and D come before the demo; VAD and visible warnings |
| ZeroGPU rules or quotas change | Docker, notebook and video as fallback |
| Too many choices on small validation sets | at most 3 configurations per question, rules fixed beforehand, test sets once |
| Whisper may have seen public benchmark data in training | cannot be checked; stated as a limitation |
| Real speech is much harder than FLEURS | reported separately, never hidden behind the FLEURS number |

## 8. Calendar

Working days; the original plan had 10. The proposal adds 3.

| Day | Work | Result |
|---|---|---|
| 5 | run A; build and run B, then B2 | model comparison, finalists chosen, targets fixed |
| 6 | build and run C | robustness report |
| 7 | D: VAD, decoding, guards | serving configuration |
| 8 | shared core, FastAPI, tests; E | service, INT8 result |
| 9-10 | F, only if B or C justify it; otherwise the language analysis | adapter or a documented "not needed" |
| 11 | Gradio demo, privacy and security tests, Docker | demo ready locally and in CI |
| 12 | G: final test, once; model card, README | final numbers |
| 13 | ZeroGPU deployment (not before 2 January), video, CV text | public demo |

Without F the plan is two days shorter.

## References

- A. Radford et al. (2022), [*Robust Speech Recognition via Large-Scale Weak
  Supervision*](https://arxiv.org/abs/2212.04356).
- A. Koenecke et al. (2024), [*Careless Whisper: Speech-to-Text Hallucination
  Harms*](https://arxiv.org/abs/2402.08021): about 1% of transcriptions contained invented phrases,
  more often with long pauses.
- [*Investigation of Whisper ASR Hallucinations Induced by Non-Speech
  Audio*](https://arxiv.org/abs/2501.11378); [*Calm-Whisper*](https://arxiv.org/abs/2505.12969).
- [Polish ASR leaderboard and
  BIGOS](https://huggingface.co/blog/michaljunczyk/introducing-polish-asr-leaderboard).
- [faster-whisper benchmarks](https://github.com/SYSTRAN/faster-whisper);
  [ZeroGPU](https://huggingface.co/docs/hub/spaces-zerogpu) and [Spaces](https://huggingface.co/docs/hub/spaces-overview) documentation, read on 22 December 2026.
- Model cards: [turbo](https://huggingface.co/openai/whisper-large-v3-turbo),
  [Parakeet](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3),
  [Qwen3-ASR](https://huggingface.co/Qwen/Qwen3-ASR-1.7B). Data:
  [MUSAN](https://www.openslr.org/17/), [RIRS_NOISES](https://www.openslr.org/28/),
  [Common Voice Turkish](https://datacollective.mozillafoundation.org/datasets/cmn2e7kbl01k2mm07gm5n1bc9).
