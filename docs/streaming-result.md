# Live text in Polish and English: result

Measured on 25 December 2026 with public validation data, no training, no final test set. Model: Nemotron 3.5 ASR Streaming (600 M parameters, OpenMDW 1.1). Reference: Cohere Transcribe 2, which hears each recording as a whole. Same recordings for every system: 400 in Polish, 280 in English. [All values](../results/streaming-51798827226/summary.json), [method](../scripts/streaming_study.py).

## Answer

**Fast enough at 560 ms on four processor cores, but about every fifth word is wrong.** It can only be a preview. The final text has to stay with the reference.

| WER in % (95% interval) | 320 ms | 560 ms | 1,120 ms | Reference |
|---|---:|---:|---:|---:|
| **Polish, all** | 23.4 (21.6 to 25.7) | 21.7 (20.0 to 23.9) | 20.8 (19.2 to 22.8) | **4.4 (3.5 to 5.5)** |
| read sentences | 19.5 | 18.6 | 17.8 | 2.6 |
| books | 20.2 | 18.6 | 18.1 | 3.4 |
| commands | 20.7 | 17.7 | 18.8 | 5.5 |
| commands with one to three words | 33.8 | 31.9 | 28.4 | 13.7 |
| commands, telephone | 35.6 | 31.8 | 28.9 | 7.6 |
| **English, all** | 19.5 (17.1 to 22.1) | 20.0 (17.6 to 22.4) | 19.0 (16.6 to 21.3) | **9.0 (7.3 to 11.0)** |
| read sentences | 11.7 | 13.1 | 11.3 | 5.0 |
| meetings | 26.0 | 26.5 | 25.9 | 14.8 |
| accents | 22.8 | 22.9 | 23.8 | 12.6 |

- **Numbers are not the reason.** The model writes "thirty six" where the data has "36". Without recordings with digits, Polish stays at 21.7% against 3.6% and English at 20.0% against 8.9% (560 ms).
- **In Polish, one letter in fourteen is wrong but one word in five:** many mistakes are only endings or parts of words. For a reader this looks better than the WER, for commands and names it does not.
- **A longer delay helps little.** The intervals of the three delays overlap in both languages.
- In English, 21 to 28 of 280 recordings stay without text, nearly all single words from a meeting such as "yeah". The reference always wrote something.

## Speed and memory

| Polish | 320 ms | 560 ms | 1,120 ms |
|---|---:|---:|---:|
| Time for one block, median and 99% | 298 / 328 ms | 270 / 337 ms | 374 / 423 ms |
| Computing time per second of sound | **1.01 s** | 0.53 s | 0.38 s |
| First text after the first sound, median | 1.1 s | 1.2 s | 1.6 s |
| Last text after the end, median | 0.8 s | 0.5 s | 0.5 s |
| Memory, highest value | 3.8 GB | 3.9 GB | 3.8 GB |

- **320 ms fails:** the machine needs longer than the sound lasts. 560 ms is the shortest delay that works.
- The jobs ran on different processors, so times of two columns cannot be compared exactly. On the slowest machine (English), 560 ms needed 0.77 s per second. That is little reserve.
- The reference needs about 0.5 s per second of sound, but only after the end, and up to 13.5 GB. **Both together do not fit into the 16 GB of a free Codespace** with these weights.
- **Where the time goes** at 560 ms: network 91%, search 8.5%, **features 0.3%**.

## What follows

1. **Features in C++ would save 0.3% of the time.** Speed is no reason to write them. Time can be won in the network (smaller number formats, another runtime).
2. **Fine-tuning cannot replace the reference.** Even 10% fewer errors would leave the preview at about 19.5% in Polish. It can be worth it as an experiment, not as the way to a good live text.
3. **A simpler candidate comes first:** let Cohere itself transcribe the sound again every second while somebody speaks, and show the words on which two runs agree. No second model, no training. On a processor it is too slow; on a free T4 it has to be measured.

Checks: our search writes the same as `transformers` for 12 of 12 recordings with the published model (CI, "Streaming check"), and for a small random model at every delay.

Limits: the waiting times are calculated from the measured time of each block, with sound that arrives in real time; network and browser are not included. The start of speech is estimated from loudness. Speech-MASSIVE is used for evaluation only (CC BY-NC-SA 4.0).
