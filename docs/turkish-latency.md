# Turkish without the long wait

Status: measured, nothing changed in the product. Written on 25 December 2026.

In the first voice trial, one Turkish recording took 17 to 21 s, an English one 1 to 4.5 s. This compares ways to make it faster without losing accuracy or inventing
more text. Scripts: [texts](../scripts/turkish_latency_study.py), [times](../scripts/turkish_speed_study.py). Data: [results/turkish-latency-1c28928](../results/turkish-latency-1c28928). No training, no test split.

## 1. Cause

Bitig is a Whisper large model. Whisper computes a window of 30 s for every recording, so "evet" costs 12 s, 10 of them in the encoder. In 32 bits, the
decoder then needs as long again for a sentence.

## 2. Speed and accuracy

Times from one machine with 4 virtual processors: 9 recordings of 8 to 21 s (median 14.7 s) and 3 single words. Errors on FLEURS validation and MediaSpeech, compared with
Bitig on a GPU **for the same recordings, without those that contain digits**, because the small model writes numbers as words. Brackets: 95% interval.

| Engine | Sentence | One word | FLEURS, difference in WER | MediaSpeech, difference in WER | Words right, of 30 | Text for sounds without speech, of 48 |
|---|---|---|---|---|---|---|
| Bitig, CTranslate2, 32 bits (now) | 24.4 s | 12.1 s | not finished in 45 minutes | | | |
| **Bitig, CTranslate2, 8 bits** | **12.4 s** | **6.5 s** | **0.0** of 34 | -0.2 [-0.7, 0.0] of 16 | **28** | 48 |
| the same with a short window | 7.7 s | 14.5 s | 0.4 [0.0, 1.0] | -2.9 [-8.4, 0.4] | **5** | 48 |
| Bitig, whisper.cpp, 8 bits | 10.5 s | 6.9 s | 0.0 | 0.0 [-0.6, 0.7] | 27 | 48 |
| the same with a short window | 6.2 s | 9.1 s | 0.2 [0.0, 0.6] | -2.6 [-8.3, 0.7] | **4** | 48 |
| Bitig, whisper.cpp, 5 bits | 39.1 s | 35.3 s | only with a short window | | | |
| seda-v0.2 *fast*, sherpa-onnx | 0.5 s | 0.1 s | 5.1 [4.1, 6.2] of 282 | 2.6 [0.7, 4.4] of 150 | 25 | 1 |
| **seda-v0.2 *balanced*** | **0.9 s** | **0.1 s** | 2.3 [1.4, 3.2] | 0.9 [-0.9, 2.7] | **28** | **2** |
| **seda-v0.2 *final*** | **1.5 s** | **0.3 s** | 1.1 [0.3, 2.0] | 0.0 [-1.9, 1.7] | 27 | 3 |

- **8 bits halve the time and change next to nothing** in the text. On another processor (AMD EPYC 7763, short window, 60 recordings), they were 1.7 times faster. How fast a codespace
  gets is not measured.
- **C++ does not help by itself.** CTranslate2 is C++ already, and whisper.cpp with 8 bits is about as fast. 5 bits are slower on this processor.
- **A short window is a trap.** Sentences survive, but Bitig then repeats "Evet. Evet. Evet." up to the limit of the text.
- **The architecture is what helps.** seda is a transducer with 66 million parameters. It may write nothing for a sound, where Whisper has to write something.

The jobs of the first script ran on four kinds of processors, so only the times of the second script are compared.

## 3. Turkish words out of nothing

The rule for English and Polish fails for Whisper ([silence.md](silence.md)). Asking the small model first works on the same recordings:

| Who decides about a single word or sound | Text for sounds, of 48 | Right words, of 30 |
|---|---|---|
| Bitig alone | 48 | 28 |
| **Bitig, if seda *balanced* hears words** | **2** | **28** |
| seda *balanced* alone | 2 | 28 |

It needs 0.1 s, and if it hears nothing, Bitig does not start, so silence no longer means waiting.

## 4. A free GPU

| Option | Assessment |
|---|---|
| Computer of the user, Codespaces | no usable GPU |
| Hugging Face ZeroGPU | [5 minutes per day](https://huggingface.co/docs/hub/spaces-zerogpu) with a free account that is older than 30 days, and Gradio only. Best option for a public demo |
| Modal | 30 dollars per month, but [a payment method is required](https://modal.com/docs/guide/billing) |
| Kaggle | for measurements, not for a service |

A GPU makes Bitig fast, but not silent, and recordings would leave our machine.

## 5. Recommendation

1. **Now:** Bitig with 8 bits, and seda *balanced* in front of it for short speech. The accuracy of sentences stays, the time halves, and invented text nearly disappears.
2. **After a trial with a microphone:** decide whether seda *final* writes the sentences too on machines without a GPU, with Bitig as the accurate option. That is a step
   from 12 s to 1.5 s for about one more wrong word in a hundred on read sentences.

Both change the models of the product, so they need approval.

## 6. Limits

- [seda-v0.2](https://huggingface.co/atasoglu/seda-v0.2) is the work of one person, new, and hardly used. Its licence is CC BY-SA 4.0: name the author, and share changed versions alike.
- Its language model was tuned on FLEURS validation, the data used here, so its result there may be flattering. It was trained on Common Voice, the source of our single
  words, and so may Bitig have been.
- It writes lower case without punctuation, and numbers as words. A formatter exists but was not measured. Foreign names are its weak point.
- 30 words, 48 sounds and 12 timed recordings show large differences only.
- The sounds went directly to the models. In the product, the detector removes most of them before.
