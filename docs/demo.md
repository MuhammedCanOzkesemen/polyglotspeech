# Showing the product in five minutes

For a person who has never seen it, on the presenter's own computer. No account is needed and nothing is stored.

## Before

- [ ] Start it at least 15 minutes earlier; the first start downloads 4 GB: `docker compose up` or `bash scripts/trial.sh --sound-check en pl` ([deployment](deployment.md))
- [ ] Open `http://localhost:8000/`, choose the language of the page, allow the microphone, and say one sentence. The first answer is the slowest
- [ ] Prefer a headset. A microphone on the table doubles the mistakes in English meetings
- [ ] Without a GPU, say in advance that a sentence takes some seconds

## The path

| | Do | What it shows |
|---|---|---|
| 1 | Polish: *Jutro o dziewiątej spotkamy się w biurze i omówimy nowy projekt.* | the text with capitals and punctuation; the clock and the wave that follows the voice |
| 2 | Open *Recording details* | model, speech found, and the time of every stage: the engineering behind the text |
| 3 | Correct a word, then record: *Zatrzymaj muzykę.* | the corrected text is kept in the list *Session* and can be opened again |
| 4 | Press the button and say nothing for three seconds | **no invented text.** The detector decides before the model is asked |
| 5 | Say only *Tak.* | a single word is written, with the note "Very short" |
| 6 | English: *Please move the meeting with Anna to Thursday afternoon.* | the same model, another language, chosen by the user |
| 7 | Copy or download the text | the result leaves the page only when the user wants it |

## Say it before somebody finds it

- It writes wrong words without a warning; that is why the page always asks to check the text.
- Single Polish words are its weakest case, and a cough can become a word.
- It is made for one person at one computer: no login, no live text, no recognition of speakers.

## Questions that will come

| Question | Answer |
|---|---|
| Did you train the model? | No, it is Cohere Transcribe 2, chosen by measurement. Our own fine-tuning of Whisper-small was worse on audiobooks and was rejected ([analysis](evaluation-results.md)) |
| How good is it? | 2.83% of the words wrong in Polish read sentences (FLEURS test set), against 4.53% for Whisper large-v3. In short commands 12.4% |
| What is your own work? | the way from the microphone to the checked text, the detection of short answers, the measurements that made the decisions, and the tests with a real browser and real models |
| Why does it miss some answers? | see the table of weaknesses in the [README](../README.md) |

If the microphone fails, show the [screenshot](web/page.png) and the results in the README. Do not present a recorded answer as a live one.
