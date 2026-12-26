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

## What is not measured yet

**The option itself has not run on a GPU.** Those numbers are a replay with one user. CI uses this page with the real model, but on a processor: that tests the way, not the times.

[notebooks/live_text_product.ipynb](../notebooks/live_text_product.ipynb) starts this server on a free Kaggle T4 and plays 40 public recordings in real time, with and without live text. Fixed before the run:

| | Limit |
|---|---|
| Failed attempts | 0 |
| Final texts that differ from the ones without live text | 0 |
| First text after the first sound, median / 95% | 2 s / 3 s |
| Extra wait for the final text, median | 0.5 s |

If one is missed, the option stays an experiment. It does not measure words again: recordings, model and settings are the ones of the studies. It sends 16 kHz sound, while a browser sends up to 48 kHz, which the server converts.
