# Names, places and dates (optional)

Off by default. When it is switched on, a button below the text finds persons, organisations, places and dates in it. The rule for switching it on is
in the plan ([#32](https://github.com/MuhammedCanOzkesemen/polyglotspeech/pull/32)), the measurement in
[#35](https://github.com/MuhammedCanOzkesemen/polyglotspeech/pull/35).

## Use

```bash
bash scripts/trial.sh --entities pl pl                     # installs what is needed
uv pip install --requirement requirements/entities.txt     # or by hand,
polyglotspeech serve --entities pl --entities en           # then with your other options
```

## Behaviour

| Rule | Reason |
|---|---|
| Runs only when the user presses the button, after the text is shown | the text never waits for it |
| Reads the text as the user corrected it | names are what people correct most |
| Never changes the text; an error gives a message and nothing else | it is an addition and not a part of the recognition |
| A new text or a correction removes the marks | they belonged to other words |
| A language that has not met the rule is marked as an experiment on the page and at the start | nobody should trust it by mistake |
| Text stays in memory and never reaches the log | the same as for the recording |
| Not available for Turkish | not measured |

Model: GLiNER2 multi (Apache 2.0), pinned, on the processor. Code: [entities.py](../src/polyglotspeech/entities.py).

## Accuracy: below the limit in both languages

Measured on 25 December 2026 on speakers who were not used to choose the settings ([result](https://github.com/MuhammedCanOzkesemen/polyglotspeech/pull/35)).
F1 on the transcripts of the product; the limit for persons, places and dates together was fixed before at 0.70.

| | Together (95%) | Person | Place | Date | Organisation, few marks |
|---|---:|---:|---:|---:|---:|
| Polish | **0.622** (0.583 to 0.657) | 0.633 | 0.586 | 0.639 | 0.431 |
| English | **0.662** (0.612 to 0.706) | 0.483 | 0.720 | 0.728 | 0.516 |

So `ACCEPTED_LANGUAGES` is empty, both languages are marked as an experiment, and nothing switches this on by itself. In Polish about four of ten marks
are wrong or have the wrong words.
