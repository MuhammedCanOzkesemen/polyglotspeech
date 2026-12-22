# Cohere Transcribe 2 for Polish and English? Plan for experiment B2

Status: **prepared, not run**. Measurements and rule were fixed on 22 December 2026, before any
result of B or B2. Nothing is trained and no test split is used.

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

The finalists come from B: the most accurate Whisper model and the most efficient one, which may be the
same model. Both go on to experiment C.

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
2. **Cost.** The routed system keeps two models loaded, so it always needs more memory and **can only win
   on accuracy**. Whisper only is proposed on cost if it is not slower either and the intervals rule out
   a loss of more than 1 point on clean speech and 2 points with babble.
3. **Otherwise the choice stays open.**

The Turkish difference enters the rule as exactly zero. The rule proposes; people decide.

## 4. What people review before deciding

| Result | Why |
|---|---|
| Size of the gain | A second model family means two code paths, two licences and two sets of failures. A demonstrated gain can still be too small for that |
| Text invented without speech | Cohere reports none on its own benchmark. Our 57 clips check this independently |
| Speech with babble | Cohere claims robustness to noise; ours is one condition, C adds more |
| Speed and memory on a T4 | The demo will run on another GPU, so this is an indication |
| Serving | faster-whisper and CTranslate2 do not support this model. A CPU version would need another runtime |
| Fine-tuning | our LoRA code is written for Whisper |

If Cohere is proposed, it goes to C together with both Whisper finalists. The final decision follows
accuracy, noise, real microphones and latency, in that order of evidence and not from B2 alone.

## 5. Limits

- Validation data chooses the model, so the winner's numbers are slightly optimistic.
- All sets are read speech, and MLS dev has 4 speakers.
- Either model may have seen the public texts or recordings in training. This cannot be checked, and a
  model published in 2026 had more opportunity. Own recordings in C are the best protection.
- The finalists are chosen on the same data that B2 uses. This favours Whisper slightly.
- Two comparisons on four sets: one isolated result is weak evidence.

## 6. Running it

[notebooks/cohere_comparison.ipynb](../notebooks/cohere_comparison.ipynb), **after B**. `FINALISTS` in the
first code cell is empty on purpose and must be filled with B's finalists and their Polish FLEURS WER; until
then the notebook stops immediately. The WER is a check: the finalists must reproduce it within 0.2
points.

Kaggle: GPU T4 x2 (one is used), Internet on, no secret, *Save Version → Save & Run All*. Expected
duration 1 to 2 hours (*estimate*; Cohere has not been timed on a T4). Cohere runs first on 16
utterances, so a loading, memory or precision problem shows within minutes. The report is
`cohere-comparison-report.zip`.

## References

- [Model card](https://huggingface.co/CohereLabs/cohere-transcribe-2.0): languages, licence, limits and
  Cohere's own measurements, read on 22 December 2026.
- [transformers documentation](https://huggingface.co/docs/transformers/main/en/model_doc/cohere_asr_v2)
  and source code of version 5.27.1.
