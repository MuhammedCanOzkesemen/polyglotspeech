# The way to version 0.1

As of 27 December 2026. 24 pull requests are open, all are drafts, and nothing is merged without the approval of the owner.

**Version 0.1 is the page for Polish and English on one computer:** pull requests #21, #22, #24, #27, #37, #40, #38 and #45. Turkish has its own model and start command. Everything else can wait.

## 1. What has to happen first

| | Who | Why |
|---|---|---|
| **Trial with a native Polish speaker**, [limits fixed before](polish-trial.md) | owner | **The gate.** If one limit is missed, nothing is merged. **Missed on 27 December 2026 and again in the repeat: single words and one of four sentences.** [Both trials](short-words.md#10-the-second-trial) |
| The same speaker reads the Polish texts of the page | owner | nobody who speaks Polish has read them |
| Approval of each merge | owner | |

## 2. Order

Each branch contains the ones before it, so the order cannot be changed.

| Step | Pull request | Note |
|---:|---|---|
| 1 | #21 short answers | |
| 2 | #22 page | |
| 3 | #24 and #27 **together** | #24 loses right answers and must never be alone on `main`. Merge #27, which contains it |
| 4 | #37 page in three languages | |
| 5 | #40 safer server, container | |
| 6 | #38 README and architecture | its conflict with `main` is solved |
| 7 | #45 new design, files | **after the trial**, which uses the page before it. It changes the page only: models, limits and the way of the sound to the server stay ([what is different](web-studio.md)) |

**#41 (names and dates) is not in 0.1.** It missed its limit: F1 0.622 in Polish and 0.662 in English against 0.70. The rule of the plan says that it is then no part of the product. #38 was built on #41; its code is now taken out again, so the program is the same as in #40.

- **Before every merge, set the base of the pull request to `main`.** Otherwise it goes into the branch before it, and `main` does not change.
- **Create a merge commit**, no squash and no rebase. Those make new commits, and every later pull request would conflict.
- Do not delete the branches. The trial uses `feat/speech-check`.
- GitHub calls all of them *mergeable*, but compares each only with its own base. This order was tried without changing a branch: no conflict.

## 3. After the merges

1. Run *Container* and *Pipeline smoke test* on `main` by hand. `main` gets only the unit tests by itself. The files after these merges are exactly those of #45.
2. Change the status in the README.
3. Tag `v0.1.0` and write the release notes. This is public and needs its own approval.

Useful, and free: protect `main` in the settings of GitHub, so that nothing gets in without a pull request and the unit tests. It is not protected now.

## 4. After version 0.1

| | State | Before a merge |
|---|---|---|
| #42 live text in Polish | confirmed on a GPU for one user | written for the page before #45: its part of the page has to be written again. It needs a GPU, and the container has none. **First after 0.1** |
| #29, #33, #34 studies of live text | finished | none; in this order |
| #35 study of names and dates | finished | none. It brings its own module for the measurement; the product does not use it |
| #41 names and dates on the page | **below the limit** | stays open as an experiment, until a model meets the limit. Its commits are in the history of #38, where its code is removed. A new version therefore needs a new branch |
| #39 short commands | finished | none |
| #28, #32 plans | finished | none |
| #31, #36, #43, #44 fine-tuning | finished. The training of Nano missed three of eight criteria, and the owner ended it on 27 December 2026 (#44) | none; kept as results, no part of the product |
| #30 C++ ring buffer | works, no measured gain | stays an experiment |
| #25, #26 Turkish hybrid | optional | conflicts in nine files. Turkish has the lowest priority |

## 5. Not needed for 0.1, but to be said openly

- **All published numbers come from validation data**, which also chose the models. The decision about Nano is made: the 2B model stays. The final test is opened once, for this system, and needs its own approval.
- One user at one computer: no login and no encryption, on purpose ([operation](deployment.md)).
- 16 GB of memory. Without a GPU a Polish sentence takes seconds.
- Not tested on a real phone, and not with a voice in Safari ([what was tested](web-studio.md#4-what-was-tested)).
