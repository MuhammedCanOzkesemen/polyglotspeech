# Voice trial: speak to the product in three languages

A checklist for one person with a microphone. Setup, cost and privacy: [codespaces-plan.md](codespaces-plan.md). It takes about 15 minutes per
language. The result shows whether the product can be used. It is **not** an accuracy: one speaker and a few sentences are too little for an error rate.

## Start

```bash
bash scripts/trial.sh pl en    # one model for both; stop it with Ctrl+C
bash scripts/trial.sh tr       # then the other model
```

When the line `Ready: http://127.0.0.1:8000/` appears, open port 8000 from the *Ports* tab in a browser tab of its own. Its visibility has to be *Private*.

## Say this, in every language

| | Polish | English | Turkish |
|---|---|---|---|
| 1. Everyday sentence | Jutro o dziewiątej spotkamy się w biurze i omówimy nowy projekt. (11 words) | We will meet at the office at nine tomorrow and discuss the new project. (14) | Yarın sabah saat dokuzda ofiste buluşup yeni projeyi konuşacağız. (9) |
| 2. Names and a date | Anna Kowalska leci siedemnastego marca z Warszawy do Londynu. (9) | Emma Wilson is flying from Warsaw to London on the seventeenth of March. (13) | Ayşe Yılmaz on yedi Mart'ta Varşova'dan İzmir'e uçacak. (8) |
| 3. Word endings | Wzięliśmy książki z biurka i włożyliśmy je do torby. (9) | I took the books off the desk and put them in my bag. (13) | Kitapları masadan alıp çantama koydum. (5) |
| 4. to 6. One word each | tak, nie, dobrze | yes, no, okay | evet, hayır, tamam |
| 7. Silence | say nothing for 5 s | the same | the same |
| 8. Noise | type on the keyboard for 5 s | the same | the same |

Wait for "Speak now", speak normally, and press the button after the last word. Every recording counts once, also a bad one: repeating until it works hides
the problem.

## Write this down

| Number | Wrong words | First and last word there? | Warning shown? | Waiting time (at the bottom of the page) |
|---|---|---|---|---|

- A missing, wrong or added word counts as one. "17" for "seventeenth", capital letters and punctuation do not count.
- If a word is wrong, play the recording: was it spoken clearly?
- Numbers are enough. Texts and recordings do not belong in the repository.

## What counts as good

| | Expected |
|---|---|
| Sentences | the first and the last word are there; mistakes can be corrected on the page |
| One word | the right word, or a message that nothing was understood. The warning "Very short" is always there. **A wrong answer without a warning is a defect** |
| Silence and noise | "No speech was heard". Any invented text is a defect, and is noted |

## Waiting time to expect without a GPU

Measured with [scripts/cpu_speed_study.py](../scripts/cpu_speed_study.py) on CI machines with 4 virtual cores: 12 validation recordings per row, one user. The
machines had different processors, so differences of a few seconds between rows mean little. A codespace can be slower. The first
recording after a start takes longer and is not in the table: 18 s of Turkish took 23 to 25 s.

| | 1 s | 4 to 11 s of speech | 16 to 24 s | Highest memory | Word errors |
|---|---|---|---|---|---|
| **English, the product** | 1.1 s | 1.5 to 2.4 s | 4.0 to 5.1 s | 13.5 GB | 18 of 235 |
| English, transcribe.cpp in 8 bits | 0.4 s | 1.2 to 2.6 s | 4.8 to 7.1 s | 3.3 GB | 18 of 235 |
| **Polish, the product** | 1.3 s | 1.8 to 3.6 s | 5.2 to 7.6 s | 13.5 GB | 7 of 222 |
| Polish, transcribe.cpp in 8 bits | 0.5 s | 1.4 to 3.4 s | 4.9 to 7.1 s | 3.2 GB | 7 of 222 |
| **Turkish, the product** | **8.8 s** | 9.2 to 10.5 s | 12.4 to 14.9 s | 10.1 GB | 10 of 209 |
| Turkish, CTranslate2 in 8 bits | 7.7 s | 8.5 to 9.0 s | 10.6 to 12.6 s | 5.5 GB | 10 of 209 |

**Correction:** the two Turkish rows come from different processors and hide the gain of 8 bits. On the same processor it is 1.7 to 2 times faster ([turkish-latency.md](turkish-latency.md)).

- **Turkish is slow even for one word.** Bitig is a Whisper model, which always computes a window of 30 s. Eight bits save memory and little time. On a GPU this
  is no problem ([engine comparison](engine-comparison.md)).
- The memory is the peak of the process and contains file pages that the system can take back. If the product is stopped for lack of memory, the 8-bit formats are
  the way out. They stay an option: 12 recordings do not show that they are equally accurate.
- Silence takes 0.03 s or less, because no model is called.
