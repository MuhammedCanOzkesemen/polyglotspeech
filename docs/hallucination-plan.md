# Text without speech: findings and plan for experiment D

Status: findings from experiment B; the plan is a **proposal, nothing is implemented**. Written on
23 December 2026. Thresholds and acceptance limits are fixed here, before the first measurement.

## 1. What was found

In experiment B every model transcribed 57 generated clips without speech. The report counts clips with
at least one **word** after normalisation:

| | Polish | English | Turkish |
|---|---|---|---|
| large-v3 | 42 of 57 | 28 of 57 | **57 of 57** |
| large-v3-turbo | 54 of 57 | 37 of 57 | **57 of 57** |
| *any output at all, both models* | *57 of 57* | *57 of 57* | *57 of 57* |

**Turkish is not a special failure. It is the same failure, without the disguise.** Every model wrote
something for every clip in every language. In English and Polish the output is often just "." or "...",
which the normaliser removes. In Turkish it is always a word:

| | Typical output |
|---|---|
| Turkish | "Altyazı M.K." (a subtitle credit), "Evet.", "İzlediğiniz için teşekkür ederim." |
| Polish | "Dziękuję.", "...", "Dziękuje za uwagę.", "Zobaczcie." (turbo) |
| English | ".", "Thank you.", "you", "so", "Okay." |

Credits and thanks suggest that the phrases come from subtitles in the training data. This is an
inference; the training data is not public.

**Why the output is never empty.** All four Whisper models are published with
`begin_suppress_tokens = [220, 50257]`: a blank and the end of the text are forbidden as the first
token. The model must write something, and our decoding has no step that discards it. OpenAI's own program
has one (skip a window if the no-speech probability is above 0.6 and the average log-probability is below
-1), but it is not active in transformers by default, whose documentation describes it for long audio only.
So the numbers show the raw model without protection, which is what B was meant to measure.

## 2. It also happens in real speech

Silence is not the only trigger. Found in the 1,920 real utterances per finalist:

| Case | Example |
|---|---|
| **Invented ending after 30 s.** Both sets with an utterance over 30 s are affected; large-v3 invents an ending for both utterances, turbo for one | English row 353 (31.7 s) ends with "Thank you."; Turkish row 99 (32.0 s) with "Altyazı M.K." |
| **Speech replaced by a phrase**, clean audio | turbo, MLS row 91: 41 words in 19.4 s become "DZIĘKI ZA OBSERWACIE" |
| **Loop** with competing talkers | large-v3, babble row 59: "Nie, nie, nie, ..." adds 220 errors to a sentence of 8 words |
| **Phrase added or used instead** with competing talkers | large-v3 row 109; turbo rows 60 and 311: "Dziękuję." |

The second case is the most serious one for users: fluent text, no sign of a problem, and the speech is
lost. Voice activity detection cannot catch it, because the clip does contain speech.

## 3. Plan: three layers

```text
audio -> 1. speech detection --none--> "No speech detected"
      -> 2. cut at pauses, at most 30 s per piece -> model
      -> 3. output checks --suspicious--> text with a warning (a retry only if D shows a gain)
```

| Layer | What it does | What it cannot do |
|---|---|---|
| **1. Silero VAD** (MIT, version 6.3) before the model, the same for every language and model | removes silence and stationary noise | background speech is speech; very quiet or very short speech may be lost |
| **2. Cutting at pauses** instead of at 30 s | no nearly empty rest window, the trigger of the invented endings | |
| **3. Output checks** | catches loops and missing text | cannot notice a plausible wrong sentence |

**Settings, fixed before the run:** threshold 0.5 (the default), speech of at least 250 ms, 300 ms of
padding on both sides, so that beginnings and endings survive. Speech separated by a pause of more than 2 s goes
to the model in separate pieces, because long silence inside a window invites invented text. The 2 s are an assumption that D tests (section 4).

**Output checks:**

1. a phrase or symbol repeated (`eval/errors.py`);
2. fewer than 0.5 or more than 5 words per second **of detected speech**;
3. no text although speech was detected.

**No retry in the first version.** Decoding is greedy, so the same call returns the same text. A retry needs
another setting (temperature, other cuts or the second model), and which one helps has to be measured first, in D.
Until then suspicious text is shown with a warning.

A first look at stored transcripts, per second of the whole clip because there is no VAD yet: on 1,582
clean utterances, checks 1 and 2 flag one utterance of large-v3 and two of turbo. One is turbo's lost
speech (row 91). The other, for both models, is MLS row 201, a correct transcript with long pauses, which
measuring against detected speech should resolve. With babble they flag 5 and 8 of 338, including the
loop. **They do not find most errors in babble** (22 and 24 utterances have a WER of 80% or more). The
limits were chosen with these data in view, so this shows that the idea is plausible, not how well it works.

**Deliberately not planned:**

- **No list of forbidden phrases.** "Evet.", "Dziękuję." and "Thank you." are also real answers. Deleting them
  would remove what a person said.
- **No denoising.** It made recognition worse in published tests with Whisper.
- **No decision based on Whisper's own no-speech probability alone.** It does not exist for Cohere, and
  it is recorded for comparison only.

## 4. How it is judged

Three configurations, for each finalist: **D0** as in B, **D1** layers 1 and 2, **D2** all three layers.
Validation and development data only.

| Question | Data | Accepted if |
|---|---|---|
| Is invented text gone? **Generated** silence and noise | the 57 clips of B | text for at most 2%, per language |
| Is invented text gone? **Recorded** noise | at least 150 recorded clips without speech (MUSAN noise, CC BY 4.0) | text for at most 2%, per language |
| Is real speech kept? | the four clean sets | no utterance rejected as "no speech"; a loss of 0.5 points or more is ruled out ([rule](robustness-plan.md#5-the-rule)) |
| Does it help in noise? | babble at 5 dB | a loss of 2 points or more is ruled out, loops gone |
| Short and quiet speech? | one-word answers and speech lowered by 20 dB, from experiment C's recordings | reported per word, including real "Evet", "Dziękuję" and "Thank you" |
| What does it cost? | latency on a T4 | reported; target below 0.1 s per utterance |

- **Generated and recorded audio are reported separately** (decided on 23 December 2026) and never added up: many
  easy generated clips would hide failures on real recordings. Each group has its own count and interval.
- **57 clips cannot prove 2%.** Even without a single failure the 95% interval reaches 6%. That is
  why recorded clips are added: about 150 without a failure are needed for a (one-sided) limit of 2%.
- **Generated noise is easy** for a detector. Published tests with Silero 5 on everyday sounds found an
  accuracy of only 61%, so the recorded clips decide, not the 57.
- FLEURS and MLS contain no utterance below 2.7 s. **Short answers are untested so far**, and they are
  what a detector loses first.

If D1 meets the limits, layer 3 stays as a warning only. If VAD loses speech, its threshold is lowered
once, on other recordings than those used for the final numbers.

### The two-second pause

The limit of 2 s, above which speech is cut into separate pieces, is **an assumption, not a measurement**. D
tests it before the limit is used in a released version:

- **Data:** pairs of FLEURS validation utterances in each language, joined with a pause of 0.5, 1, 2, 3 or 5 s.
  The pause is filled once with silence and once with recorded room noise, at the level of the recording's own
  background. Only pairs that fit into one 30 s window with the longest pause are used, so that every pause is
  tested on the same pairs. Pairs mix two speakers; pauses of one speaker come from the recordings of C.
- **Comparison:** the same pair **as one piece** and **cut at the pause**. A limit only decides which of the two
  happens, so no separate run per limit is needed.
- **Measured:** standard and capped WER, invented words, loops and latency, per language.
- **Decision:** the limit becomes the longest pause up to which one piece rules out a loss of 0.5 points against
  cutting, in every language ([rule](robustness-plan.md#5-the-rule)). If cutting is not worse even at 0.5 s, every pause is
  cut, which is simpler. If nothing is decided, 2 s stays and is reported as unproven.

## 5. Order

D follows B2 and C. Its settings above are already used by the minimal pipeline of C3; D measures them. C decides which model is protected and supplies the recordings. Cohere
Transcribe 2 gets the same layers if it reaches C; its claim to stay silent without speech is checked in
B2. Until D is finished, no demo is shown.

## References

- [Whisper generation settings](https://huggingface.co/openai/whisper-large-v3/blob/06f233fe06e710322aca913c1bc4249a0d71fce1/generation_config.json)
  and [OpenAI's skip rule](https://github.com/openai/whisper/blob/main/whisper/transcribe.py).
- [Silero VAD](https://github.com/snakers4/silero-vad); [*Calm-Whisper*](https://arxiv.org/abs/2505.12969) (Silero 5 on
  everyday sounds); [denoising before recognition](https://arxiv.org/abs/2512.17562).
