# Live text from Cohere every 2 seconds in Polish: confirmation

Status: **run once on 25 December 2026: confirmed, see [live-confirmation-result.md](live-confirmation-result.md).** Everything below was fixed before the run and is unchanged. Nothing is trained, nothing is connected to the product, and the reference system stays as it is.

## 1. Why

In the [first measurement](live-preview-result.md), an attempt every 2 s met every limit in Polish. But the plan had named 1 s, and 2 s was selected after the numbers were known. This run asks one question: **does the same setting meet the same limits on recordings that did not take part in the selection?** English has no candidate and is not part of it.

## 2. The rule

| | |
|---|---|
| Setting | Cohere, one attempt every 2 s, only after the speech detector found somebody. **No other interval is judged**, although the table of the comparison contains them |
| Limits | the ones of the [plan](live-preview.md), section 3, unchanged: [`failed_limits`](../src/polyglotspeech/eval/live.py) |
| What decides | all 400 recordings of the six known sets together, as in the first measurement |
| Yes | no limit is missed. The setting becomes the confirmed candidate for an option that is off by default. Connecting it is a separate decision of the owner |
| No | one limit is missed. The setting is dropped, and **not tried again on other recordings**. A changed method, such as cutting the sound at fixed words, would need a new plan |
| Broken run | a mechanical check fails. The numbers are not used, and the same recordings are run again |

**Reported as well, decides nothing** (chosen now, so that it cannot be selected later):

- **recordings with less than 0.3 s of silence before the first word.** The first measurement showed that the first text is too late there. I expect a median of about 2.3 s, above the limit of 2 s;
- **recordings over 10 s**, where the final text waited 0.76 s longer (median);
- **speeches in the European Parliament**: other speakers, longer speech.

If one of these misses a limit, the result names it as a limit of the option.

## 3. The recordings

| Set | Number | Where from | New in it |
|---|---:|---|---|
| short commands | 80 | Speech-MASSIVE, validation, second file | recordings that the first study left over |
| commands, and by telephone | 80 + 80 | the same, first file | recordings |
| read, and by telephone | 80 + 40 | FLEURS, validation | recordings **and sentences**: 83 sentences were left over |
| books | 40 | MLS, dev | segments |
| *parliament* | *80* | VoxPopuli, validation, at most two of a person | *recordings and speakers* |

**What "new" does not mean:**

1. The speakers of commands and books are partly the same as before. These data have no others outside their test files, which stay closed. The parliament is there for this reason.
2. Cohere was once chosen as the reference on data that include FLEURS validation and MLS dev. The live text was never measured on these recordings.
3. The training files of FLEURS, MLS and VoxPopuli would have been larger. They are not used, because Nemotron [was trained on these data sets](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b). The limit "half of Nemotron" would then compare against a text that it may know.

Licences: FLEURS and MLS CC BY 4.0, VoxPopuli CC0, Speech-MASSIVE CC BY-NC-SA 4.0 (evaluation only). Transcripts are not added to this repository.

## 4. Running it

[notebooks/live_confirmation.ipynb](../notebooks/live_confirmation.ipynb) on Kaggle: *GPU T4 x2* (one is used), *Internet on*, no token. About 1.5 hours, *estimate* from 61 minutes for 400 recordings in the first measurement. The first minutes try both systems on two recordings. The last lines say **CONFIRMED** or **NOT CONFIRMED**, or that the run may not be used.
