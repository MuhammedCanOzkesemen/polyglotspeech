# Polish fine-tuning of the streaming model: data and plan

Status: **postponed on 25 December 2026, still a goal.** The data are chosen and nothing is trained. The preview with Cohere is measured first (pull request #33). Every run on a GPU needs the owner's approval.

## 1. Why, and why not

The model for live text, [Nemotron 3.5 ASR Streaming](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b), makes about twice as many errors in Polish as in English according to its card. The final text comes from Cohere, which has little left to gain in clean Polish, and does not change.

**The measurement came first** (pull request #29, 400 Polish recordings, 560 ms): 21.7% wrong words against 4.4% with the reference, commands of one to three words 31.9% against 13.7%.

- The gap is real, so there is something to learn.
- It is also so large that training cannot close it: 10% fewer errors would mean about 19.5%. **The result would be a better preview and a clean experiment, not a better final text.**
- My recommendation is therefore to measure the simpler way first: Cohere itself, run again every second while somebody speaks. If that works on a free T4, the product does not need this training for live text. It stays a goal of the project for its own sake: a Polish fine-tuning that holds on unknown speakers, which E1 did not reach. The target (streaming model, or the short words of the reference) is then chosen again.

## 2. The data

Chosen by [polish_training_data.py](../scripts/polish_training_data.py) from text and speaker columns, twice with the same result in CI. SHA-256 of the list: see [the summary](../results/polish-training-data/summary.json).

| Set | Source | Licence | Recordings | Hours | Speakers | Largest speaker | Effective speakers |
|---|---|---|---:|---:|---:|---:|---:|
| train | VoxPopuli (European Parliament) | CC0 1.0 | 2,349 | 6.0* | 87 | 1.3% | 80.6 |
| train | MLS (audiobooks) | CC BY 4.0 | 1,246 | 5.2 | 9 | 24.1% | 4.7 |
| train | FLEURS (read sentences) | CC BY 4.0 | 2,841 | 9.2 | not published | unknown | unknown |
| **train** | | | **6,436** | **20.4** | 96 + FLEURS | | |
| **select** | VoxPopuli, other speakers | CC0 1.0 | 200 | 0.5* | 20 | 5.0% | 20.0 |

\* Estimated from the number of words; the source gives no length without the sound.

| Rule | Reason |
|---|---|
| At most 30 recordings of a member of parliament and 300 of a reader | in all of MLS, one voice has 64% of the recordings |
| The 20 speakers of "select" are never trained on | the checkpoint must not be chosen by known voices |
| Each source has a third of every epoch | E1 learned one kind of recording and lost on another |
| Texts that share eight words in a row with FLEURS validation, MLS dev or Speech-MASSIVE validation are left out | none was found; the script proves on a known case that the search works |
| Speaker numbers and the list stay out of the repository | speeches of politicians can show political opinions (GDPR, Art. 9) |

**What the data cannot do.** (1) MLS has few voices: only its text and sound are varied. (2) FLEURS publishes no speakers for Polish, so a voice could be in its training and validation part. FLEURS therefore decides nothing. (3) **Single words are missing**, although they are the known weakness. Common Voice has them (CC0), but the download now needs an account at Mozilla. That is the owner's decision; without it, short phrases are cut at pauses that the voice detection finds.

(4) MLS dev is no independent domain here: three of its four books are also in the training part of MLS, read by other people. No text is shared.

## 3. What is different from E1

| | E1 | Now |
|---|---|---|
| Domains | FLEURS only | three, equal shares |
| Hours | about 9 | 20.4 |
| Learning rate | 3e-4 | 3e-5 |
| Adapter | rank 16, factor 2 | rank 16, factor 1, on the encoder only |
| Sound | clean | half of it with a room, noise or a telephone |
| Choice of the checkpoint | validation part of the same data | 20 unknown speakers |
| Strength afterwards | full | 0.5, fixed before the run |

Rooms and noise for training must not be those of our robustness test: simulated rooms of RIRS_NOISES (the test uses its real rooms), and noise made from several training voices at once.

## 4. Steps

| Step | GPU (Kaggle T4, free) | Decides |
|---|---:|---|
| 0. Feasibility: loss on 20 recordings, memory for the longest, overfitting on 8 | 15 to 30 min | does it work on a T4 at all? |
| 1. Run A with the values above, one seed | to be calculated from step 0, at most 6 h | go on or stop |
| 2. Run B with **one** change that the errors of run A suggest | at most 6 h | the better of both |
| 3. The chosen run with a second seed | at most 6 h | is the gain larger than chance? |

Known obstacle for step 0: `transformers` calculates the loss with `torchaudio`, which is not in our lockfile. The Kaggle image has to provide a version that fits.

A run stops when "select" has not improved in three checks. No values are searched beyond run A and B.

## 5. When is it a success?

Measured with 560 ms delay, on data that was not trained on. **Fixed before the first run:**

| Data | Condition |
|---|---|
| Speech-MASSIVE validation, commands, 105 unknown speakers (evaluation only, CC BY-NC-SA) | errors at least 10% lower, and the 95% interval over speakers excludes zero |
| The same, only recordings with one to three words | not worse: interval of the difference reaches at most +2 points |
| The same through a telephone | not worse: at most +1 point |
| English: FLEURS validation and AMI | not worse: at most +0.5 points each |
| Speed and memory | unchanged, because the adapter is merged into the weights |

If a condition fails, the published model stays in use and the result is reported. The final test sets stay closed until one model is chosen, and are then read once.
