# What do we build beyond a ready-made model? Plan for three contributions

Status: **order, targets and limits decided on 23 December 2026, nothing is implemented**. Decisions and open proposals are in
[section 8](#8-decisions-and-open-proposals). Work starts after experiments B2 and
[C](robustness-plan.md). Training stays conditional and needs separate approval.

## 1. Goal

**A system that knows where it may be wrong, corrects only what the audio supports, and answers quickly.**

| Order | Contribution | Needs training? | Stops if |
|---|---|---|---|
| 1 | Reliability layer: marks words that are probably wrong | no | it finds too few wrong words |
| 2 | Name correction: uses the user's own list of names, checked against the audio | no | a simple prompt with the names works equally well |
| 3 | C++ speech engine and its comparison with Python | no | never: the comparison is always made and published. The engine enters the product only with a gain |
| conditional | LoRA on the chosen model; a small draft model for speed | yes | C1 or C3 shows no need |

The parts exist in research; the combination, and measurements for inflected Polish and Turkish names, were not found in our
search. That is not proof that nobody has done it, so we do not claim to be first.

## 2. What the stored results of B say

Calculated from B's transcripts of FLEURS validation; no model was run. Names are found by a rough rule (capital letter
inside a sentence), so these are indications.

| large-v3 | Polish | Turkish | English |
|---|---|---|---|
| Name words, and how many are wrong | 279, 46 wrong | 394, 78 wrong | 625, 97 wrong |
| WER on names / on all other words | 16.5% / 4.1% | 19.8% / 5.5% | 15.5% / 3.5% |
| **Turbo writes something else at a wrong name** | **60%** | **42%** | **42%** |
| Turbo has the right name there | 30% | 5% | 7% |
| Wrong name is close in spelling (at most a third differs) | 54% | 47% | 45% |

**Consequences:**

1. **The reliability layer must not be the only gate for name correction.** Turbo's disagreement misses 40 to 58% of the wrong
   names: both models often make the same mistake. It may support a decision, but candidates are found by similarity to the list.
2. A search by similar spelling can reach about half of the wrong names, not all of them.
3. Some "errors" are only another spelling ("Zimbabve" and "Zimbabwe") or an error in the reference. The real gap is
   smaller than the table suggests.
4. FLEURS contains mostly foreign places and people. The names in a contact list are different and need their own test.

## 3. Reliability layer

**Output:** every word gets a probability of being correct; the least certain are marked for the user.

| Step | Signal | Extra cost while running |
|---|---|---|
| R0 | the model's own token probabilities, lowest value per word | almost none |
| R1 | R0, margin to the second choice, position and length of the word | almost none |
| R2 | R1 and disagreement with turbo | a second model: 0.40 s (median) and 1.7 GB |

R1 and R2 combine the signals in a logistic regression with a handful of weights, small enough to read and to test.

**R2 has to earn its place.** Run one after the other, large-v3 and turbo need 1.32 + 0.40 = 1.72 s (*calculated*), above the
limit of 1.5 s. Work on [language models](https://arxiv.org/html/2612.35041) found that a second, smaller model often adds
little to the first model's own probabilities. R2 is used only if it finds at least 5 points more of the wrong words with
the same number of marks, the interval of that gain is above zero, and the whole system stays within the latency limits.

| Requirement on clean speech, per language | Limit |
|---|---|
| Marked words | at most 5% |
| Marks that are right | at least 50% |
| Wrong words that are found | at least 40% |

For comparison: turbo's disagreement alone marked 2 to 4% of the words in B; 49 to 61% of the marks were right and 30 to 48% of the
wrong words were found.

- **Data:** B's four clean sets hold about 35,800 words, 1,660 of them wrong. Probabilities were not stored, so C1 records
  them. Weights are fitted and judged on different speakers or, where these are unknown, different sentences.
- **Not visible to this layer:** missing words, 10 to 17% of the errors on clean speech. A mark needs a word to sit on.
- **In noise** a quarter of the words can be wrong. Then the system shows one message for the sentence instead of colouring it.

## 4. Name correction

**Input:** a list supplied by the user, for example contacts. It stays in memory for the request and is never stored or logged.

```text
list -> inflected forms ("Kowalski" -> "Kowalskiego", "Ayşe" -> "Ayşe'ye")
text -> words that sound similar to a form on the list -> the model scores both versions against the audio
     -> clear support: replace and show it as a correction;  otherwise: leave the text unchanged
```

**Baselines come first.** The simple solution may be enough:

| | Method | Why |
|---|---|---|
| N0 | no list | starting point |
| N1 | names given to the model as a prompt (built into Whisper and faster-whisper) | almost free. Known risk: [names appear that nobody said](https://github.com/SYSTRAN/faster-whisper/issues/1356), and long lists do not fit |
| N2 | similar sound, then replace | the usual [method in research](https://arxiv.org/html/2508.20700) |
| N3 | N2 and the check against the audio | our proposal; justified only if it beats N1 and N2 |

**A technical trap.** The model already preferred its own text, so the name will usually score lower even when it is right. "The
better score wins" would correct almost nothing. A small loss has to be allowed, and its size is what balances corrections against
wrong insertions. It is set on FLEURS and MLS and then frozen; the measurement uses other data.

**Inflection:** Polish forms from Morfeusz 2 (BSD licence, forms list included), Turkish suffixes from a small table of rules. Surnames
that are missing in the dictionary get the endings of similar ones. English needs only the possessive form.

### How the error rate is measured

"Below 0.5%" needs a unit. Ours: **utterances in which no listed name is spoken and the system nevertheless changes a word.**

| Group | Question | Limit | Utterances per language |
|---|---|---|---|
| **A. No listed name is spoken** | Does it leave normal text alone? | below 0.5% | 2,100, at most 5 changed |
| **B. A similar name is spoken** ("Kowalska" said, "Kowalski" listed) | Does it write the wrong person? | below 5% | 210, at most 5 changed |
| **C. A listed name is spoken** | Does it help? | at least 10 names repaired for each correct word destroyed, and a significant sign test | at least 40 names that N0 gets wrong |

**Why 2,100.** The limit must hold for the upper end of a one-sided 95% interval, not just for the observed rate:

| Allowed wrong changes | Utterances needed | Chance to pass if the true rate is 0.1% | ... if it is 0.2% |
|---|---|---|---|
| 0 | 598 | 55% | 30% |
| 1 | 947 | 76% | 44% |
| 3 | 1,549 | 93% | 63% |
| **5** | **2,100** | **98%** | **75%** |
| 8 | 2,884 | 100% | 87% |

598 utterances would be enough in theory, but a good system would fail almost every second time by bad luck.

- **Group A alone is not enough:** a system that never corrects anything reaches 0%. Group B matters most to a user, because a message
  to the wrong person is worse than a misspelt name.
- **Data:** Common Voice dev (CC0) in all three languages, never the test split. Group A gets lists of 100 names that do not
  occur in the sentence, one list per utterance, drawn with a fixed seed. Lists of 10 and 1,000 are reported, not decided on.
  Group B uses the same recordings of names, with a similar name on the list instead of the right one.
- **Before anything is built, the data is counted.** If a language has fewer than 40 wrong names in group C, its benefit is reported as "not
  shown". Synthetic speech may help development but never supports the final claim.
- **Names that are also words** (Turkish "Deniz", sea; Polish "Zając", hare) are counted apart. The spelling is the same and only the capital letter
  changes, which WER does not see.
- **GPU time:** 2,100 utterances take about 14 minutes with large-v3 (*calculated* from B: 6.2 s per batch of 16). Scoring runs only for candidates.

## 5. C++ speech engine

**The comparison is certain, the use in the product is not** (decided on 23 December 2026). We write our own small C++ program and
compare it with the Python service. The result is published even if Python wins.

| In scope | Out of scope |
|---|---|
| audio buffer, voice detection, end of speech, call of the model, a small command line program with time measurement | own matrix kernels, own model format, a graphical interface, live text |

| Compared on the same recordings and hardware | |
|---|---|
| Quality | WER with the limits of the [robustness plan](robustness-plan.md#5-the-rule), loops, text without speech |
| User experience | time from the end of speech to the final text (median and 95th percentile), start time, longest pause under load |
| Resources | peak memory, size of the installation |
| Maintenance | lines of own code, dependencies, build time, what a new model version requires |

- **One engine in the product.** `whisper.cpp` (MIT) already contains voice detection and has a simple C interface. C3 measures it next to the other
  engines, so its accuracy is tested once.
- **It enters the product if** it passes the limits for another engine **and** lowers the median latency by at least 15% or the memory by at least
  30%. A smaller gain does not pay for maintaining two languages.
- **C3 decides what is optimised first**: the stage that costs the most time.
- **First experiment: shorter windows.** Whisper always computes 30 s, but our clean utterances fill 39% of that on average.
  `whisper.cpp` can shorten the window. The gain on a T4 is limited: turbo needs 0.40 s in total with an encoder of the same size,
  so at most that much of large-v3's 1.32 s can be the encoder. On a CPU or a phone the share may be larger. Known risk: loops when the window is short.
- **Quality of the code:** unit tests, address and undefined-behaviour sanitizers, the same test recordings as Python. It is built and tested in
  GitHub Actions and measured on Kaggle, never on the Windows machine.

## 6. Conditional work

| Work | Condition | Notes |
|---|---|---|
| **LoRA on the chosen model** | C1 shows a demonstrated, specific weakness, for example distant microphones | The model hears clean audio and teaches a copy that hears the degraded version; no transcripts needed. Adapter scale (alpha / r) of 0.5 or less: E1 used 2.0 and was better at a quarter of its strength; a [study on Swiss German](https://arxiv.org/html/2606.07608) reports loops at 2.0 and none at 0.2, although it changed other settings too. Memory on a T4 is unknown and tested first |
| **Draft model for large-v3** | large-v3 misses the latency limit with every engine in C3 | A small network proposes words and large-v3 checks them, so the text stays practically the same. A [similar project](https://github.com/maxkuo-gc/whisper-draft) reports 2.7 to 3.5 times faster text generation |

**Not planned:** free rewriting by a language model (it can change correct text), voting of three models (no gain on clean speech in
B), turbo as a draft model ([1.02 to 1.27 times](https://arxiv.org/html/2507.21522) on a CPU).

## 7. Cost and value

The role is a speech recognition engineer at Samsung R&D Poland. The [advertisement of 18 December
2026](https://freehire.me/jobs/speech-recognition-engineer-asr-samsung-r-d-institute-poland-xvqcmgn7), read on a job portal, **expects** strong Python
and work on building, deploying and improving speech models and tools. C, C++ or Java, named entity recognition and further European languages are **optional**.

| | Effort | GPU time (*estimate*) | New dependencies | Main risk | Value for the role |
|---|---|---|---|---|---|
| **Reliability layer** | small | none beyond C1 | none | the model's own probabilities are too weak | **high**: measurement, calibration, visible to every user |
| **Name correction** | medium | 1.5 to 2.5 h | Morfeusz 2 | the simple prompt is as good; too few test names | **high**: names, inflection, language knowledge |
| **C++ engine** | medium to large | 1 to 1.5 h | `whisper.cpp`, CMake | effort without a gain | **medium**: optional in the advertisement, good evidence for deployment |
| **LoRA** | medium; code exists | 4 to 7 h | none | other languages get worse | **high if needed**; E1 already shows the method |
| **Draft model** | medium | 3 to 6 h, about 20 to 70 GB of temporary files | none | disk space; speed gain disappears in other engines | medium |

## 8. Decisions and open proposals

**Decided on 23 December 2026:**

| Topic | Decision |
|---|---|
| First complete version | after the reliability layer, before name correction |
| Wrong insertions | below 0.5% in group A, together with groups B and C (section 4). To be tightened to 0.2% if the first version passes easily |
| Gate of name correction | similarity to the list and the check against the audio; the reliability score only supports them |
| Losses | limits fixed beforehand; "not decided" counts as not passed ([rule](robustness-plan.md#5-the-rule)) |
| `whisper.cpp` | fourth engine in C3 |
| C++ | the comparison is always made and published |

**Order:** B2, minimal pipeline, C3, C1 (records probabilities), voice detection (D), reliability layer, **first complete version**, name
correction, C++ engine and comparison. Each step ends with a decision.

**Proposed, not decided:**

| Topic | Finding | Proposal |
|---|---|---|
| Language detection | the roadmap lets the system detect the language, but every measurement so far was given the right one | measure it on C1's recordings, by length; until then the user chooses |
| Readability | our WER ignores punctuation and capitals. With both, large-v3 goes from 5.1% to 9.0% in Polish, 7.3% to 14.5% in Turkish and 4.8% to 10.9% in English (B, no new run) | report it as a second number; it needs no GPU |
| Several users at once | latency is measured one request at a time | measure 1, 2 and 4 parallel requests in C3; beyond the limit, a clear waiting message |
| Turbo first, large-v3 for uncertain sentences | could give short waiting times without training | calculate it from C1's stored results, only if large-v3 is too slow. Compare it with the draft model before training anything |
| General language analysis | [ARCHITECTURE.md](../ARCHITECTURE.md) still plans three separate tool chains for entities, word classes and keywords, and Whisper-small as the model | drop it in favour of name correction, and rewrite the document after B2 |
| Extra CPU version in INT8 (experiment E) | large models are probably too slow on two free cores | keep only as a row in the C++ comparison |
