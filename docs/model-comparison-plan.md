# Which Whisper model? Plan for experiment B

Status: **done**, see [section 8](#8-result). Measurements and rule were fixed on 22 December 2026, before
any result. Nothing is trained, no test split is used, and no candidate has a head start.

## 1. Question

Which pretrained Whisper model should the project build on: medium, large-v3 or large-v3-turbo?
Whisper-small is measured again as the reference, not as a candidate. The background is in
[quality-roadmap.md](quality-roadmap.md).

| Model | Parameters | Licence | Revision |
|---|---|---|---|
| `openai/whisper-medium` | 764 M | Apache 2.0 | `abdf7c39ab9d` |
| `openai/whisper-large-v3` | 1,543 M | Apache 2.0 | `06f233fe06e7` |
| `openai/whisper-large-v3-turbo` | 809 M | MIT | `41f01f3fe87f` |

## 2. What is measured

| | Measurement | Data |
|---|---|---|
| Accuracy | WER, paired bootstrap as on day 4 | FLEURS validation in Polish, English and Turkish; MLS dev in Polish |
| Robustness | WER with six competing talkers at 5 dB | FLEURS Polish validation, mixed with its own utterances |
| | clips for which text is invented | 57 generated clips of silence, white and pink noise and mains hum, in each language |
| | loops, overlong, truncated and empty outputs | all five sets |
| Cost | latency (median, 95th percentile) and peak memory, one utterance at a time | 50 Polish utterances, twice |
| | time per hour of audio and peak memory in batches of 16 | 96 Polish utterances, twice |

All models run in one session on one T4, in FP16, with greedy decoding. Babble and noise are
generated from a fixed seed, so the models hear identical audio and no further dataset is needed.

## 3. The rule

`polyglotspeech.eval.selection` applies the same steps to every candidate. It sees measurements,
not names; a test exchanges the names and checks that only the name in the result changes.

1. **Accuracy, Polish first.** A model beats another one if it is demonstrably better on at least
   one Polish set (FLEURS, MLS, babble) and demonstrably worse on none.
   - **Losses in English and Turkish count:** it does not win if it is demonstrably worse there by
     more points than it gains on clean Polish speech.
   - Without a demonstrated difference in Polish, English and Turkish decide in the same way.
   - A beaten model is out, however fast it is.
2. **Cost, only between models that do not beat each other.** The cheaper one is proposed if the
   95% intervals also rule out a relevant loss: more than 1 point on clean speech in any of the three
   languages, or more than 2 points with babble. Cheaper means lower latency or memory, and neither
   more than 10% higher.
3. **Otherwise the choice stays open** and is made on the full table.

"Demonstrably" means that the 95% interval of the paired difference excludes 0 and, on MLS, that this
does not depend on the block length.

## 4. Why this way

- **No weighted score.** One number for accuracy, speed and memory needs weights that nobody can
  justify, and it hides which model loses what.
- **"Inconclusive" is not "equal".** A cheaper model must show that it does not lose much; a wide
  interval is not enough. This can leave the choice open, which is better than a false certainty.
- **The limits in step 2 are judgements about which loss is acceptable.** At the proposed Polish
  target of 8% WER, 1 point is already 12% more errors.
- **They were tightened before any result**, on 22 December 2026, from 1.5 points in Polish, 2 in
  English and Turkish and 3 with babble. Those values followed the expected width of the intervals,
  which is a reason about the data and not about the user.
- **The price: step 2 will rarely decide.** The interval on 338 utterances is expected to be about
  ±0.9 to ±1.1 points wide in Polish and ±1.1 to ±1.4 in Turkish. Two equally good models would pass all
  five limits in roughly 5-15% of cases, instead of 55-85% before (*estimate* from the stored
  Whisper-small runs, scaled to lower error rates and assuming independent sets). "Open" is therefore the
  likely outcome if no model wins on accuracy. It means "not proven", not "equally good" and not
  "worse".

## 5. What people review before deciding

The rule proposes; it does not adopt a model. These results are deliberately not in it:

| Result | Why it is reviewed, not automated |
|---|---|
| Text invented without speech | voice activity detection will run before the model (experiment D). It matters if the finalists differ clearly |
| Loops and other decoding failures | they already raise the WER; the count shows which safeguards are needed |
| Batch speed and memory | relevant for offline use and for the choice of hardware |
| Targets | the proposed targets in the roadmap are confirmed or corrected once, with these results |

## 6. Limits

- Validation data chooses the model, so the winner's numbers are slightly optimistic. The test
  splits are used once, at the end.
- 338 utterances per language cannot show small differences. With 15 comparisons between
  candidates, some differences can look demonstrated by chance; one isolated result is weak evidence.
- MLS dev has 4 speakers. All sets are read speech.
- Artificial babble and generated noise separate models, but do not replace real rooms and
  microphones. That is experiment C.
- Whisper may have seen the public texts during training. This cannot be checked.
- Speed holds for a T4 with transformers. Another runtime can change the order.

## 7. Running it

[notebooks/model_comparison.ipynb](../notebooks/model_comparison.ipynb) on Kaggle: GPU T4 x2 (one is
used), Internet on, no secret, *Save Version → Save & Run All*. Expected duration 1.5 to 2 hours
(*estimate*; about 6 hours of audio per model). It is independent of the diagnosis of E1.

The notebook stops unless the installed code is the pinned commit, and it fails at the end if a
mechanical check fails: complete sets, pinned models, Whisper-small within 0.2 points of its
published results, different transcripts per model, same environment. The report is
`model-comparison-report.zip`.

## 8. Result

Run on 23 December 2026 with code commit `8662d1c`, on one T4. All mechanical checks passed, and all 1,582
stored transcripts of Whisper-small came out identical to the earlier runs. Raw data:
[results/model-comparison-8662d1cd95b0](../results/model-comparison-8662d1cd95b0).

| WER in % | Polish FLEURS | Polish MLS | Polish, babble 5 dB | English | Turkish |
|---|---|---|---|---|---|
| **large-v3** | **5.12** | **5.08** | 30.02 | **4.79** | **7.30** |
| **large-v3-turbo** | 5.51 | 5.67 | 30.42 | 5.30 | 7.64 |
| medium | 8.66 | 9.04 | 37.26 | 5.81 | 10.40 |
| small (reference) | 17.27 | 14.65 | 80.24 | 7.00 | 16.06 |
| *proposed target* | *8* | *8* | | *5.5* | *10* |

| One Polish utterance at a time | median | 95th percentile | GPU memory |
|---|---|---|---|
| large-v3 | 1.32 s | 2.34 s | 3.37 GB |
| large-v3-turbo | 0.40 s | 0.58 s | 1.69 GB |
| medium | 0.95 s | 1.78 s | 1.71 GB |

Turbo minus large-v3, in points (positive: turbo is worse):

| Set | Difference (95% CI) | Conclusion |
|---|---|---|
| Polish FLEURS | +0.39 (-0.19 to +0.93) | inconclusive |
| Polish MLS | +0.59 (+0.02 to +1.42) | worse |
| Polish, babble | +0.40 (-8.22 to +5.29) | inconclusive |
| English | +0.51 (+0.07 to +1.00) | worse |
| Turkish | +0.35 (-0.23 to +0.94) | inconclusive |

**The rule proposes large-v3, by accuracy.** Both finalists meet every proposed target; medium is beaten by
both and is out.

**Decision of 23 December 2026:** large-v3 (most accurate) and large-v3-turbo (most efficient) both go to B2 and
C. The final choice follows noise, real microphones and latency.

### How firm is it?

These checks were made **after** seeing the result. They explain it and do not change the rule's outcome.
Most are recomputed in CI by `tests/test_model_comparison_result.py`.

- **The lead of large-v3 on clean speech is real but small.** It is ahead on all five sets; the mean
  over the four clean ones is 0.46 points (0.17 to 0.77). Neither of the two demonstrated differences would survive
  a correction for five comparisons.
- **On MLS, one utterance makes much of the difference.** Turbo replaced 41 words of clean speech by "DZIĘKI ZA
  OBSERWACIE" (row 91). Without it the difference is +0.34 (0.00 to +0.71). The error is genuine and
  not a reason to exclude the row. The rule's proposal does not depend on MLS: English alone gives the same one.
- **With babble, large-v3 is probably clearly better, and one loop hides it.** Its output for row 59 ("Nie, nie,
  nie, ...") has 220 errors for 8 words. Without this row turbo is 3.98 points worse (+2.18 to +5.69), and
  3.87 (+2.14 to +5.55) if no utterance may count for more than 100%. Experiment C has to confirm this with
  other noise.
- **Babble at 5 dB is hard for both:** about every fourth to third word is wrong.

### Text without speech

Both finalists wrote something for all 57 clips in all three languages, not only in Turkish. Cause and plan:
[hallucination-plan.md](hallucination-plan.md).
