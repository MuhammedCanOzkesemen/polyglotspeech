# Live text from Cohere: result

> **Later:** the Polish setting of 2 s was [confirmed on other recordings](live-confirmation-result.md). The text below is kept as it was written before.

Measured on 25 December 2026 in one session on a free Kaggle T4 (FP16), commit `e723fe9`, on 400 Polish and 280 English recordings of public validation data. All mechanical checks passed, and both systems make as many mistakes as in the [first study](streaming-result.md). Limits and method were fixed before the run: [live-preview.md](live-preview.md). [All numbers](../results/live-preview-e723fe9ec99e/summary.json).

## Decision

| | Polish | English |
|---|---|---|
| Planned test, one attempt every second | **not passed** (first text) | **not passed** (wrong words, first text) |
| Every 0.5 s | not passed (speed) | not passed (wrong words, fixed words, speed) |
| Every 2 s | **meets every limit** | not passed (wrong words, first text; both by a small margin) |
| Consequence | **2 s is a provisional candidate.** It has to be confirmed on other recordings before it is used | **no candidate.** English keeps the final text only |

**Why "provisional" and not "passed"?** The plan names one attempt every second. The interval was part of the rule, and 2 s was selected after the numbers were known. The limits did not change, but the test did. The automatic proposal in the notebook was therefore right to say "none", and it was a weakness of the plan to give a rule for one of the three intervals only.

The reference system and its final text do not change.

## The settings against the limits

Two values are the median and 95%. **Bold** misses a limit.

| Polish | Limit | 0.5 s | 1 s (planned) | 2 s | Nemotron 560 ms |
|---|---|---:|---:|---:|---:|
| Wrong words in the preview | 11.9%, half of Nemotron | 8.3% | 7.0% | 6.4% | 23.7% |
| Changes per word | 0.2, otherwise only fixed words | 0.35 | 0.23 | 0.13 | 0.68 |
| First text that counts | 2 s / 3 s | 1.6 / 2.5 s, fixed | **2.3 / 3.4 s**, fixed | 1.8 / 2.5 s, all | 1.0 / 1.7 s, all |
| Fixed but changed | 2% | 1.8% | 1.0% | 0.6% | 20.8% |
| Real-time factor of the preview | 0.7 | **0.75** | 0.54 | 0.32 | 0.08 |
| Extra wait for the final text, median | 0.5 s | 0.24 s | 0.09 s | 0.00 s | 0.00 s |

| English | Limit | 0.5 s | 1 s (planned) | 2 s | Nemotron 560 ms |
|---|---|---:|---:|---:|---:|
| Wrong words in the preview | 9.06%, half of Nemotron | **10.61%** | **9.48%** | **9.16%** | 18.11% |
| Changes per word | 0.2, otherwise only fixed words | 0.46 | 0.31 | 0.196 | 0.54 |
| First text that counts | 2 s / 3 s | 1.3 / 2.6 s, fixed | **2.3 / 3.4 s**, fixed | **2.2** / 2.5 s, all | 1.1 / 2.2 s, all |
| Fixed but changed | 2% | **3.2%** | 1.7% | 1.3% | 15.0% |
| Real-time factor of the preview | 0.7 | **0.75** | 0.47 | 0.25 | 0.08 |
| Extra wait for the final text, median | 0.5 s | 0.20 s | 0.04 s | 0.00 s | 0.00 s |

For Nemotron, the changes include the replacement by the final text of Cohere. The speech detector makes little difference: without it, every interval misses the same limits.

**Cost and memory.** Cohere is loaded for the final text anyway, so a preview needs no further model (4.1 GB on the GPU; Nemotron adds 1.2 GB). For one minute of Polish speech the GPU works 26 s with a preview every 2 s, 12 s with Nemotron, and 7 s without a preview.

## How reliable is the Polish 2 s setting?

**For it:** a second implementation of the replay gives the same numbers. In 1,000 random draws of the speakers it met every limit each time (1 s: 129 of 1,000). Mistakes, changes and speed are far from their limits.

**Against it:**

1. **The first text depends on silence before speech.** The first attempt starts 2 s after the recording, not after the first word. The Polish recordings begin with 0.57 s of silence (median), the English ones with 0.07 s. Polish recordings with less than 0.2 s of silence have their first text after 2.3 s, as in English. With less than about 0.3 s of silence, the limit of 2 s is missed in any language.
2. **Long sentences delay the final text.** Over 10 s of sound the median extra wait is 0.76 s, above the limit for the whole. 19% of all Polish recordings wait more than 0.5 s. A running attempt cannot be stopped.
3. **Short commands gain little.** With one to three words, 15% of the words in the preview are wrong, and 12 of 80 recordings end before the first attempt. The final text comes 0.3 s after the end anyway.
4. **It needs a GPU.** The free Codespace of the product has none.

Points 1 to 3 were found after the run. They explain the result and decide nothing.

## English

2 s misses the limit for wrong words by 0.1 points, which is far inside the uncertainty (-1.3 to +1.4 points). But it also misses the first text, and only 1 of 1,000 random draws met every limit. Clean read sentences alone would pass; meetings and accents do not. Choosing the easy recordings afterwards would be a new rule.

The limit itself was hard here: half of Nemotron (9.06%) is about the error rate of Cohere's *final* English text (9.04%). A preview can hardly be better than the final text. That is a lesson for the next plan, and no reason to change this one.

Nemotron at 560 ms is faster and cheaper in both languages, but in English 18% of the words shown are wrong, and in Polish 24%. It stays the fallback of the plan. My recommendation is not to show it.

## Recommendation

1. **Connect nothing now.** Finish the microphone trial and phase 1 first.
2. **Polish:** later, one confirmation of exactly one setting: 2 s, speech detector on, the same limits, on recordings that no study has used. One value is added beforehand: the first text of recordings with less than 0.3 s of silence. About one hour on a free T4, *estimate*. It needs the owner's approval.
3. **English:** no preview. The final text comes about 0.5 s after the end (median, T4).
4. If the confirmation succeeds: an option that is off by default, for longer dictation, and only with a GPU.
5. Cutting the sound at fixed words would shorten the wait of point 2, but it is new development. It should wait until the confirmation shows that a preview is wanted.
