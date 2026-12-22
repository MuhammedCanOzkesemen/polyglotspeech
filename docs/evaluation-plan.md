# Day 4 plan: evaluating the fine-tuned model

Status: **proposal, for review**. Written while E1 was training and before its result was known,
so the rules below cannot be fitted to the outcome. The FLEURS and MLS test splits are not used.

## 1. What is compared

The base model and the E1 adapter are both evaluated with `polyglotspeech eval` in **one
notebook session** (same GPU, package versions, batch size and code commit):

| Run | Data | Purpose |
|---|---|---|
| base, adapter | FLEURS pl validation (338 utterances) | primary comparison |
| base, adapter | MLS Polish dev (512 segments) | out-of-domain check |

The base model is run again instead of reusing the Day 2 result, because the GELU kernel setting
changed since then. The WER values logged during E1 are not used for the comparison either: they
come from the training pipeline (mixed precision, unmerged adapter).

The adapter is downloaded at a pinned commit, safetensors only, and merged into the base model in
FP32 before the conversion to FP16.

## 2. Statistics

- **Primary endpoint:** the difference in corpus WER on FLEURS validation. CER, MLS and every
  subgroup are secondary and descriptive.
- **Method:** paired cluster bootstrap, 10,000 replicates, fixed seed, 95% percentile interval.
  Whole FLEURS sentences (143) are resampled, with all their recordings, for both systems.
- **Decision:** `better` if the interval is entirely below 0, `worse` if entirely above 0,
  otherwise `inconclusive`. Inconclusive means that no difference was shown, not that the
  systems are equal.

Why sentences and not utterances, measured on the stored Day 2 baselines:

| Language | WER | 95% CI, utterances | 95% CI, sentences | Width ratio |
|---|---|---|---|---|
| Polish | 17.27% | 15.77 – 18.83% | 15.48 – 19.09% | 1.18 |
| English | 7.00% | 6.11 – 7.91% | 5.79 – 8.31% | 1.40 |
| Turkish | 16.06% | 14.56 – 17.56% | 14.07 – 18.20% | 1.38 |

Treating recordings as independent would overstate the precision in every language.

**Limitation: selection.** The E1 checkpoint was chosen by its WER on this same validation split,
so its WER is optimistic, and the bootstrap does not correct for that. A `better` on validation
justifies going on to the final test; it is not the final result.

## 3. Out-of-domain check on MLS Polish

`facebook/multilingual_librispeech`, revision `2e83e61`, CC BY 4.0, 2.08 h, 16,228 words. Checked
on the actual file:

- **Only 4 speakers, one chapter each.** The result holds for these four readers and does not
  generalise to new speakers. Resampling 4 speakers would not give a usable interval. Instead,
  blocks of 10 consecutive segments (54 blocks, about 2.5 minutes each) are resampled within each
  speaker, and the WER is also reported per speaker.
- **No digits in the references.** Numbers are spelled out, while Whisper often writes digits, so
  the absolute WER is too high. If fine-tuning changes how numbers are written, this also affects
  the difference; the `number` substitutions show whether it does.
- **Literary, partly archaic text** without punctuation or casing, cut at pauses.

MLS is a guard, not a second chance: a `worse` on MLS is reported next to a gain on FLEURS as
domain adaptation at the cost of generality, and is the main argument for E3. The other 11 Polish
speakers (103.6 h) are in the MLS train split. They are left untouched here, because using them
for evaluation would rule them out as E3 training data.

## 4. Error analysis

`polyglotspeech compare` writes, from the stored transcripts and without a model:

- substitution, deletion and insertion rates;
- substitutions by type: `number`, `diacritics`, `ending` (suggests an inflection error),
  `similar` (at most a third of the letters differ), `other`; and merged or split words;
- decoding failures with their row indices: empty, truncated, overlong, repeated phrases;
- WER by duration, by presence of digits and, for MLS, by speaker;
- the utterances that improved or got worse the most, to read by hand.

These are simple string rules, not a morphological analysis. On the Polish baseline, 306 of 813
substitutions are `similar` and 135 `ending`: over half are near misses, not unrelated words.
There is one overlong output and no empty, truncated or repeating one, so an increase after
fine-tuning would stand out.

## 5. Speed

`polyglotspeech bench` times transcription only, on decoded audio in memory, after an untimed
warm-up batch, three times. The `elapsed_seconds` of an evaluation also contains reading, decoding
and scoring, so it is not used as a speed result.

| Measurement | Setting | Answers |
|---|---|---|
| Latency p50 / p95 | T4, batch size 1, 100 utterances | what one user waits for |
| Real-time factor | T4, batch size 16, 100 utterances | throughput |
| Peak GPU memory | both | what hardware is needed |

The merged adapter has the base model's architecture, so the same speed is expected; it is
measured once to confirm it, since the length of the output also matters. CPU INT8 is left to the
serving decision: it needs a new dependency and a separate check that quantisation keeps the WER.

## 6. What follows from E1's outcome

| E1 outcome | Day 4 |
|---|---|
| `improved` | everything above |
| `not_improved` | no adapter exists; error analysis of the base model, then decide on E2 |
| `not_compared` | find out why step 0 or a best checkpoint is missing first |

| FLEURS | MLS | Conclusion |
|---|---|---|
| better | better or inconclusive | adapter becomes the candidate for the final test |
| better | worse | domain adaptation; report both, consider E3 before the final test |
| inconclusive | any | no improvement claimed; consider E2 |
| worse | any | keep the base model |

## 7. Commands

```bash
polyglotspeech eval --lang pl --split validation --output-dir base/fleurs
polyglotspeech eval --lang pl --split validation --adapter OWNER/REPO@COMMIT --output-dir e1/fleurs
polyglotspeech compare --baseline base/fleurs --candidate e1/fleurs --output fleurs.json
polyglotspeech bench --lang pl --batch-size 1 --output speed.json
```

Add `--dataset mls` to the `eval` commands for the out-of-domain check. A Kaggle notebook that runs
all of it, pinned to a merged commit and to the adapter's commit, follows once E1 has finished.

## References

- M. Bisani, H. Ney (2004), *Bootstrap estimates for confidence intervals in ASR performance
  evaluation*, ICASSP.
- Z. Liu, F. Peng (2020), [*Statistical Testing on ASR Performance via Blockwise
  Bootstrap*](https://arxiv.org/abs/1912.09508), arXiv:1912.09508.
- V. Pratap et al. (2020), *MLS: A Large-Scale Multilingual Dataset for Speech Research*,
  Interspeech.
