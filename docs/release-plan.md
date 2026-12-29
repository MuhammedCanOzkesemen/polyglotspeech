# The way to version 0.1.0

As of 29 December 2026. Nothing is merged, closed, released or published without the approval of the owner.

**Version 0.1.0 is the page for sentences in Polish, English and Turkish.** Single words are a known limit. What it has to reach: [acceptance-v0.1.0.md](acceptance-v0.1.0.md).

## 1. What is left, in this order

| | Step | Who | Why here |
|---:|---|---|---|
| 1 | **The nine merges** of section 2 | after the approval of the owner | the demo links to `main`, whose README is still an old one, and the deployment works only from `main` |
| 2 | Settings of section 4, then the [deployment](public-demo.md#5-deployment-from-github) into the **private** Space | owner | tries it while nobody else is there, and brings the repaired links |
| 3 | The private Space on an iPhone in Safari, and in Firefox | owner | visitors come with a phone |
| 4 | A native speaker reads the Polish texts of the page, above all the question about the consent | owner | nobody who speaks Polish has read them, and a consent has to be understood |
| 5 | Pillow 13.1.0, expected on 2 January 2027 | | [not a condition](security-review.md#pillow-in-the-demo) |
| 6 | **Make the Space public, as a preview** | owner decides | K1 to K3 are not measured, so it is not called 0.1.0 |
| 7 | K2 and K3: ten sentences for each language on an iPhone and a laptop | owner and a native Polish speaker | [step by step](device-trial.md), about 10 minutes for each of six combinations |
| 8 | K1: the [final test](../notebooks/final_test.ipynb), first the rehearsal, then once with `FINAL = True` | owner starts it after the approval | last, because nothing may be changed for it afterwards |
| 9 | [Release notes](release-notes-v0.1.0.md) and README with the measured numbers, tag `v0.1.0` | after the approval of the owner | only if all criteria are met |

## 2. Merges

Each branch contains the ones before it, so the order cannot be changed.

| Step | Pull request | |
|---:|---|---|
| 1 | #21 | short answers |
| 2 | #22 | page |
| 3 | #27 | contains #24, which loses right answers and must never be alone on `main` |
| 4 | #37 | page in three languages |
| 5 | #40 | safer server, container |
| 6 | #38 | README and architecture |
| 7 | #45 | new design, files |
| 8 | #46 | both trials and the study of short words |
| 9 | #47 | criteria, security, demo, this plan |

- **Before every merge, set the base of the pull request to `main`.** Otherwise it goes into the branch before it, and `main` does not change.
- **Create a merge commit**, no squash and no rebase. Those make new commits, and every later pull request would conflict.
- Do not delete the branches.
- Afterwards run *Container*, *Pipeline smoke test* and *Public demo* on `main` by hand.

## 3. The other pull requests

Closed without a merge, after the owner agrees. Branches and discussions stay, and their results are in [experiments.md](experiments.md).

| Pull request | Comment when closing |
|---|---|
| #25, #26, #29, #30, #31, #33, #34, #35, #36, #39, #43, #44 | *Finished study. The result is in docs/experiments.md; the code stays on this branch, because the product does not use it.* |
| #28, #32 | *This plan has been carried out. The results are in docs/experiments.md.* |
| #41 | *Below its limit of 0.70 (0.622 in Polish, 0.662 in English), so it is not part of the product. The branch stays as an experiment.* |

**#42, live text, stays open.** It is the first candidate after 0.1.0. Its page has to be written again for the new design.

## 4. Settings of the repository

Only the owner can change these. All are free.

| Where | What | Why |
|---|---|---|
| *Settings → Rules* | `main` only through pull requests, with the checks `check (3.12)`, `check (3.13)` and `CodeQL` | `main` is not protected |
| *Settings → Advanced Security* | private vulnerability reporting | [SECURITY.md](../SECURITY.md) sends people there; without it the button is missing |
| *Settings → Advanced Security* | Dependabot alerts | known vulnerabilities between two pull requests |
| *About*, description | *Speech recognition for Polish, English and Turkish in the browser: measured models, checked text, nothing stored.* | the present one promises NER, POS tagging and LoRA, which are not in the product |
| *About*, topics | add `cohere-transcribe`, `voice-activity-detection`, `gradio`; remove `lora`, `named-entity-recognition`, `nlp` | the same reason |
| *About*, website | the address of the demo, when it is public | |

## 5. To be said openly

- **All published numbers come from validation data**, which also chose the models, until K1 has been measured.
- The two trials with a Polish speaker missed their limits.
- One user at one computer: no login and no encryption, on purpose ([operation](deployment.md)).
- Until K2: not tested on a real phone, and not with a voice in Safari ([what was tested](web-studio.md#4-what-was-tested)).
