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
