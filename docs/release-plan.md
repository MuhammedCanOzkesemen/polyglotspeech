# The way to version 0.1.0

As of 29 December 2026. Nothing is merged, closed, released or published without the approval of the owner.

**Version 0.1.0 is the page for sentences in Polish, English and Turkish.** Single words are a known limit. What it has to reach: [acceptance-v0.1.0.md](acceptance-v0.1.0.md).

## 1. Done

- The pull requests of version 0.1.0 are merged. Seventeen others are closed; their results are in [experiments.md](experiments.md), and their branches stay.
- `main` changes only through pull requests with green tests. Dependabot alerts and private vulnerability reporting are on.
- The demo runs in a **private** Space. The owner tried all three languages on an iPhone, also without free GPU time ([results](public-demo.md#without-free-time-the-processor)).

## 2. Before the preview

| | Step | Who | Why |
|---:|---|---|---|
| 1 | **A native speaker reads the Polish texts of the page**, above all the question about the consent | owner | nobody who speaks Polish has read them, and a consent has to be understood |
| 2 | **Make the Space public, as a preview** | owner decides | K1 to K3 are not measured, so it is not called 0.1.0 |
| 3 | Open it without an account in a private window, on a phone and in Firefox | owner | a private Space cannot show what a visitor without an account sees |
| 4 | Address of the demo in *About* and in the README | after step 3 | |

Pillow 13.1.0, expected on 2 January 2027, is [not a condition](security-review.md#pillow-in-the-demo).

If something is wrong after step 2: *Settings → Pause*, or set the Space to private again.

## 3. From the preview to version 0.1.0

| | Step | Who | Why here |
|---:|---|---|---|
| 1 | K2 and K3: ten sentences for each language on an iPhone and a laptop | owner and a native Polish speaker | [step by step](device-trial.md), about 10 minutes for each of six combinations |
| 2 | K1: the [final test](../notebooks/final_test.ipynb), first the rehearsal, then once with `FINAL = True` | owner starts it after the approval | last, because nothing may be changed for it afterwards |
| 3 | [Release notes](release-notes-v0.1.0.md) and README with the measured numbers, tag `v0.1.0` | after the approval of the owner | only if all criteria are met |

Afterwards, live text ([#42](https://github.com/MuhammedCanOzkesemen/polyglotspeech/pull/42)) is the first candidate. Its page has to be written again for the new design. The update of CTranslate2 ([#48](https://github.com/MuhammedCanOzkesemen/polyglotspeech/pull/48)) waits as well, so that the engine for Turkish does not change shortly before.

## 4. To be said openly

- **All published numbers come from validation data**, which also chose the models, until K1 has been measured.
- The two trials with a Polish speaker missed their limits.
- One user at one computer: no login and no encryption, on purpose ([operation](deployment.md)).
- Until K2: tried on a real iPhone, but its accuracy there is not measured ([what was tested](web-studio.md#4-what-was-tested)).
