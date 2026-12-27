# Live text in Polish

An option: text appears while somebody still speaks, and the usual final text replaces it. **Off by default. Only Polish, only Cohere Transcribe 2, only with an NVIDIA GPU.**

```bash
polyglotspeech serve --route pl=cohere-transcribe-2 --live pl
```

Without a GPU, with another model or in another language the command stops before it loads anything, and says why.

## What it does

1. While somebody speaks, the page sends all of the sound so far, for the first time after 2 seconds. The next time comes after the previous answer, and after at least 2 more seconds.
2. The server looks for speech. Without any, nothing is written. Otherwise the model transcribes the whole beginning again. That is why earlier words can still change, and the page says so.
3. After the recording the page removes the live text and asks for the final text, exactly as without the option.

| Protection | |
|---|---|
| The final text never depends on it | same request, same settings, same model |
| The final text goes first | while one is made, live text is refused at once. An attempt that already runs cannot be stopped, so the final text waits for one attempt at most |
| One attempt at a time | a second visitor gets no live text at that moment, instead of a queue |
| A failure stays invisible | the page shows nothing new, and the recording goes on |
| It ends after 30 seconds | the longest recording of the measurement. The page says so, and the final text contains everything |
| Nothing is stored | neither sound nor text; errors are logged without the words |

## What was measured

By replaying the measured times of a T4 on 400 recordings that no study of live text had used: confirmed. The report and the raw numbers are in pull request #34.

| | Limit | Result |
|---|---|---:|
| Wrong words in the live text | 11.9% | 5.7% |
| First text after the first sound, median / 95% | 2 s / 3 s | 1.86 / 2.51 s |
| Changes per word | 0.2 | 0.16 |
| Extra wait for the final text, median / 95% | 0.5 s / none | 0.00 / 1.04 s |

Known limits: the first text takes 2.30 s (median) if somebody speaks at once, and short commands often end before the first attempt. English missed its limits, Turkish was not measured.

## The running product on a GPU

[notebooks/live_text_product.ipynb](../notebooks/live_text_product.ipynb) started this server on a free Kaggle T4 and played 40 public recordings (FLEURS validation, 4 to 23 seconds) in real time, each with and without live text. The limits were fixed before the run. **All are met, so the option is confirmed for one user. It stays off by default.**

| | Limit | Result |
|---|---|---:|
| Failed attempts | 0 | 0 of 150 |
| Final texts that differ from the ones without live text | 0 | 0 of 40 |
| First text after the first sound, median / 95% | 2 s / 3 s | 1.39 / 2.52 s |
| Extra wait for the final text, median | 0.5 s | 0.12 s |

Run on 26 December 2026 with commit `883d1b7`; [numbers](../results/live-text-product-883d1b7/result.json), without texts. All values were calculated again from the 40 rows.

**The price is at the slow end.** The final text came after 1.17 s instead of 1.02 s (median), but after 2.95 s instead of 1.79 s in the slowest 5%. In 15 of 40 recordings the extra wait was longer than 0.5 s, in 6 longer than 1 s, at most 1.73 s. This happens when somebody stops while an attempt is running. The limit was set for the median only.

**Not measured:**

- **More than one user.** The final text of one person can wait for an attempt of another.
- The words. Recordings, model and settings are the ones of the studies, so their numbers are used.
- Sound of a real browser on a GPU. The run sent 16 kHz; a browser sends up to 48 kHz, which the server converts.
- Real conversations. The recordings are read sentences.
