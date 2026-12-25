# Speech or a cough? A second opinion for short sounds

Status: an option of `serve`, off by default. **Recommended for English, not yet for Polish.** Written on 25 December 2026. No training, no final test set.

[silence.md](silence.md) listens twice to short unclear speech and shows only a repeated text. On other microphones this loses right answers: in a telephone band, 65 right
Polish answers became 29. This page explains why and compares another solution with the **reference**, the system of the voice trial.

## 1. Cause

It is the second transcription, not the limit of 0.98. With more of the room around it, Cohere often writes nothing for "tak" or "nie", exactly as it does for a cough. In Polish a
repeated text therefore cannot separate words from noise, whatever the limit is.

## 2. The solution

A small classifier of everyday sounds, CED (17 ms per sound, 87 MB), hears the short sound alone and with one second around it. One score joins its opinion with the probability
of the voice detector. Below the limit, the page asks the user to repeat, and the speech model is not called.

- Only speech shorter than 1.5 s is judged. Sentences are never touched.
- **How it was chosen:** weights and limit on 824 words and 840 sounds, both languages together; the limit keeps 98% of these words. A second set of recordings decided between 95%
  and 98%, so it is no independent proof. Section 3 is. [The stored classes](../results/sound-check-choice) repeat the choice, in CI too.
- **Rejected:** Parakeet v3 as a judge. It wrote words for 342 of 414 sounds.

## 3. Comparison on unused recordings

The three systems get the same files, from the recording to the text. Four simulated microphones (headset, laptop, telephone band, far away), 70 other words and 84 sounds of other people
for each; short speech of real microphones; 40 sentences. [Script](../scripts/reference_comparison.py), [all rows](../results/reference-comparison-8ad5f84).

| | Reference | Listen twice | **Sound check** |
|---|---|---|---|
| **English**, right words of 280 | 235 | 231 | **234** |
| English, text for 336 sounds | 65 | 17 | **17** |
| English, real microphones, right of 360 | 182 | 182 | 180 |
| **Polish**, right words of 280 | **150** | 132 | 144 |
| Polish, telephone band, right of 70 | **34** | 24 | 31 |
| Polish, text for 336 sounds | 15 | 8 | **6** |
| Polish, real microphones, right of 120 | 99 | 99 | 99 |
| WER of sentences, English and Polish | 2.47%, 3.38% | the same | the same |
| Median time for a sound without speech, English | 0.90 s | 1.07 s | **0.05 s** |
| Median time for a word, English and Polish | 0.94 s, 0.95 s | 1.10 s, 0.98 s | 0.96 s, 0.99 s |

## 4. Reading

- **Better than listening twice** in both languages. That rule is therefore switched off here; without the option, the product is the reference again.
- **English: worth it.** Three of four invented texts disappear, for 3 of 417 right answers.
- **Polish: a small loss against the reference remains.** 6 of 249 right answers disappear, all with simulated microphones, and none is won. The reference invents little in Polish, so the
  gain is 9 texts of 336 sounds. **Polish should keep the reference** until the test with a native speaker shows which of the two disturbs more.
- **A larger problem is behind it.** Even the reference writes only 150 of 280 single Polish words correctly, against 235 in English. On real Polish recordings it is 99 of 120. Part of
  this is the material, single words cut out of sentences by a program; the rest is the model. No check of sounds can repair that.

## 5. Limits and risks

- The same 70 words and 84 sounds are repeated for each microphone. The numbers are not 280 independent words. In Polish only 8 different sounds produced text at all.
- The microphones are simulated. The real recordings are cut close to the speech and contain no coughs.
- **Licence:** the weights of CED are Apache 2.0. The converted files that we load name no licence of their own; the code repository of CED is GPL 3.0 and is not used.
- It needs sherpa-onnx, an optional dependency ([requirements/engines.txt](../requirements/engines.txt)).

**Decided on 25 December 2026:** English gets the sound check, Polish keeps the reference. The option names the language, `serve --sound-check en`, and stays off
until the merge is approved. Try it with `bash scripts/trial.sh --sound-check en`; `bash scripts/trial.sh pl en` starts the reference.
