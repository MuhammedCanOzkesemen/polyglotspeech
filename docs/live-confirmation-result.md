# Live text from Cohere every 2 seconds in Polish: result of the confirmation

**Confirmed.** On 400 recordings that no study of live text had used, the setting met every limit that was fixed before. It is now the candidate for an option that is off by default and needs a GPU.

Run once on 25 December 2026 in a free Kaggle session (Tesla T4, FP16, 94 minutes), commit `a25ee4c`. Rule, recordings and limits: [live-confirmation.md](live-confirmation.md). [All numbers](../results/live-confirmation-a25ee4c0737b/summary.json).

## 1. The decision

| | Limit | First measurement | **Confirmation** | |
|---|---|---:|---:|---|
| Wrong words in the preview | 11.9%, half of Nemotron 560 ms | 6.4% | **5.7%** (4.6 to 7.3) | met |
| Changes per word | 0.2 | 0.13 | **0.16** | met |
| First text, median / 95% | 2 s / 3 s | 1.8 / 2.5 s | **1.86 / 2.51 s** | met |
| Fixed but changed | 2% | 0.6% | **0.8%** | met |
| Real-time factor of the preview | 0.7 | 0.32 | **0.31** | met |
| Extra wait for the final text, median | 0.5 s | 0.00 s | **0.00 s** | met |

The preview does not change the final text (WER 3.82%). No other interval is judged.

## 2. How it was checked

- The notebook that ran is cell by cell the one in this repository, on the pinned commit, without an error or a reused measurement.
- A second implementation of the replay, written again from the definitions, read the 960 raw rows: **143 of 143 values are the same**, and no limit is missed.
- No recording is shared with the first measurement. Two of the 80 short commands have the same words as an earlier one, spoken in another recording.
- In 1,000 random draws of the speakers every limit was met 946 times. The other 54 missed the first text. **That is the narrow limit**; all others are far away.

## 3. Where it is weaker

These groups were named before the run. They decide nothing and are limits of the option.

| | Recordings | First text | Limit of 2 s | Extra wait | Wrong in the preview |
|---|---:|---:|---|---:|---:|
| Less than 0.3 s of silence before speech | 101 | **2.30 s** | **missed**, as expected | 0.00 s | 4.9% |
| Over 10 s | 82 | 1.78 s | met; but 0.22 changes per word, slightly above 0.2 | 0.48 s | 4.2% |
| European Parliament: other speakers | 80 | **2.18 s** | **missed** | 0.00 s | 7.7% |

1. **The first attempt starts 2 s after the recording, not after the first word.** Whoever speaks at once waits longer. The page shows "Speak now" before a person starts, which should help, but that is an expectation and not a measurement.
2. **The final text can come later.** 57 of 400 recordings (14%) wait more than 0.5 s longer, and 5% more than 1 s, because a running attempt cannot be stopped. The median time after the end is 0.58 s instead of 0.51 s.
3. **Short commands gain little:** 22 of 80 end before the first attempt.
4. **All speakers of books, and most of the commands, were known from the first measurement.** Only the parliament has entirely new ones. There the preview stays far better than Nemotron (7.7% against 29.4% wrong words), but the first text is late.
5. The times belong to a T4. On a processor one attempt takes seconds.

## 4. Consequence

- **Polish:** may be offered as an option: one attempt every 2 s, only after the speech detector found somebody, all words shown, only with a GPU, off by default. It is a separate change, and its real times in the page have to be measured on a GPU as well.
- **English and Turkish:** no preview. English missed its limits in the first measurement, Turkish was not measured.
- The rule allowed one attempt. This setting is not measured again to improve the numbers.
