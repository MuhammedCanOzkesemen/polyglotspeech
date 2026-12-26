# The way to version 0.1

As of 26 December 2026. 23 pull requests are open, all are drafts, and nothing is merged without the approval of the owner.

**Version 0.1 is the page for Polish and English on one computer:** pull requests #21, #22, #24, #27, #37, #40, #41 and #38. Turkish has its own model and start command. Everything else can wait.

## 1. What has to happen first

| | Who | Why |
|---|---|---|
| **Trial with a native Polish speaker**, [limits fixed before](polish-trial.md) | owner | **The gate.** If one limit is missed, nothing is merged |
| The same speaker reads the Polish texts of the page | owner | nobody who speaks Polish has read them |
| The README of #38 conflicts with `main` | developer | #23 changed it later. The README of #38 replaces it; the other files of `main` stay |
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
| 6 | #41 names and dates | an experiment below its limit, off by default |
| 7 | #38 README and architecture | after the conflict is solved |

- **Before every merge, set the base of the pull request to `main`.** Otherwise it goes into the branch before it, and `main` does not change.
- **Create a merge commit**, no squash and no rebase. Those make new commits, and every later pull request would conflict.
- Do not delete the branches. The trial uses `feat/speech-check`.
- GitHub calls all of them *mergeable*, but compares each only with its own base. The conflicts here were found by merging in this order without changing a branch.

## 3. After the merges

1. Run *Container* and *Pipeline smoke test* on `main` by hand. `main` gets only the unit tests by itself. The code after these merges is the one that was tested in #38; only two older documents of `main` are added.
2. Change the status in the README.
3. Tag `v0.1.0` and write the release notes. This is public and needs its own approval.

Useful, and free: protect `main` in the settings of GitHub, so that nothing gets in without a pull request and the unit tests. It is not protected now.

## 4. After version 0.1

| | State | Before a merge |
|---|---|---|
| #42 live text in Polish | confirmed on a GPU for one user | conflicts with #41 in six files, because both add an option. It needs a GPU, and the container has none. **First after 0.1** |
| #29, #33, #34 studies of live text | finished | none; in this order |
| #35 study of names and dates | finished | contains two files of #41 in an older form: keep those of #41 |
| #39 short commands | finished | none |
| #28, #32 plans | finished | none |
| #31, #36, #43, #44 fine-tuning | the GPU trial of Nano is waiting | after the decision about the training |
| #30 C++ ring buffer | works, no measured gain | stays an experiment |
| #25, #26 Turkish hybrid | optional | conflicts in nine files. Turkish has the lowest priority |

## 5. Not needed for 0.1, but to be said openly

- **All published numbers come from validation data**, which also chose the models. The final test is opened once, best after the decision about Nano: then it measures the system that stays.
- One user at one computer: no login and no encryption, on purpose ([operation](deployment.md)).
- 16 GB of memory. Without a GPU a Polish sentence takes seconds.
- Tested in Chrome only, not in Firefox, Safari or on phones.
