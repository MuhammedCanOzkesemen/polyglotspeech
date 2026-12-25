# Live text from Cohere itself: plan

Status: **measured on 25 December 2026, see the [result](live-preview-result.md).** The plan below is unchanged since before the run. Nothing is trained, nothing is connected to the product, and the reference system stays as it is.

## 1. The question

The streaming model Nemotron has 21.7% wrong words in Polish, the reference Cohere 4.4% ([measurement](streaming-result.md)). Cohere has no live mode. But while somebody speaks, it can transcribe everything that was said so far, again and again. **Is this preview better than Nemotron, and is a free GPU fast enough?** If yes, no second model and no training is needed for live text.

The final text is the one of today in every variant. Only the preview is compared.

## 2. What is measured

| | |
|---|---|
| Data | the same 400 Polish and 280 English recordings as for Nemotron: read, commands, short commands, books, telephone, meetings, accents. Validation data only |
| Cohere | every beginning of a recording (0.5 s, 1 s, 1.5 s, ...) and the whole, FP16 |
| Nemotron | 320, 560 and 1,120 ms, FP16, **on the same GPU in the same session** |

The time and text of each beginning are measured once. A tested [replay](../src/polyglotspeech/eval/live.py) then shows what a person would have seen with a new attempt every 0.5, 1 or 2 seconds. The replay has one GPU: a slow attempt delays the next one and the final text.

| Measure | Meaning |
|---|---|
| Wrong words in the preview | mistakes among the words on the screen while somebody speaks; words that are still missing do not count |
| First text, first fixed text, first right word | seconds after the first sound, median and 95%. "Fixed": two attempts agree |
| Word delay | from a word in the sound until it stays on the screen (place of the word estimated, for comparison only) |
| Changes per word | words that changed or disappeared, including the change to the final text. One word at the beginning counts with everything after it, as in the literature |
| Fixed but changed | words shown as fixed that the final text corrects; a single wrong word counts once, also if it stands at the beginning |
| Real-time factor, computing seconds per minute | cost of the preview, and of the final text |
| Final text after the end | with the preview on the same GPU |
| Memory | highest value on the GPU and of the process |

## 3. Limits, fixed before the run

Cohere with an attempt **every second**, only after the speech detector found somebody, becomes the candidate for live text if all of this holds **in Polish and in English, each for itself**:

| | Limit | Reason |
|---|---|---|
| Wrong words in the preview | at most half of Nemotron 560 ms | otherwise the higher cost is not justified |
| First text | median at most 2 s, 95% at most 3 s | *own judgement* |
| Changes per word | at most 0.2 | called "low revision" in the [literature](https://arxiv.org/abs/2004.03643); if only this fails, only fixed words are shown and their first text has to meet the limit above |
| Fixed but changed | at most 2% | a word that looks final has to be right |
| Real-time factor of the preview | at most 0.7 | room for the final text on the same GPU |
| Extra wait for the final text | median at most 0.5 s | the preview must not make the product slower |

If one language passes and the other does not, they are decided separately. If both fail, Nemotron 560 ms stays the candidate for a preview, and its fine-tuning has a clear reason.

## 4. What I expect

*An assumption, written down before the measurement.* On a T4, Cohere needs about 1 s for a sentence of 10 s ([measured](../results/cohere-comparison-4bc1009d719e/bench-cohere-transcribe-2-batch1.json)). The cost of a preview grows with the length of the sentence: short commands should pass easily, and the real-time factor could fail for sentences over 10 s. The usual remedy is to cut the sound at words that are already fixed. It is built only if this measurement shows that it is needed.

## 5. Differences in hardware

- Nemotron and Cohere are compared **only within this session**, on one T4. The published times of [the first study](streaming-result.md) come from processors without a GPU, on different machines, and are not mixed with these.
- Accuracy can be compared with the first study. The notebook checks that both systems write as many mistakes on the T4 (FP16) as on the processor (FP32), within 0.5 points.
- Network, browser and other users are not included. One T4 is shared with nobody.

## 6. Running it

[notebooks/live_preview.ipynb](../notebooks/live_preview.ipynb) on Kaggle, *GPU T4 x2* (one is used), *Internet on*, no token. The first minutes try every system on two recordings, so that an error does not cost hours. Finished parts are reused if a run breaks off.
