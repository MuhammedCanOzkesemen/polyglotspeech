# Nano: GPU trial, clean data, fewer wrong labels

Follows [the feasibility study](polish-finetuning-feasibility.md), whose success criteria stay as they are. **No full training. The product is not changed.**

The rules of sections 1 to 3 were fixed on 26 December 2026, before the first measurement, and were not changed. Results: section 4. [Numbers](../results/nano-preparation-a211f74), commit `a211f74`, without texts.

## 1. GPU trial: limits

[The notebook](../notebooks/nano_trial.ipynb) runs [one script](../scripts/finetuning_trial.py) on a free Kaggle T4. It takes a few training steps on public recordings and throws the result away.

| | Limit |
|---|---|
| Memory | at most 13 GB for every size of batch |
| Numbers | every loss is a number, and at most 3 of 12 steps are skipped because of FP16 |
| Learning works | 8 recordings by heart: the loss falls to a tenth, and at least 7 of 8 texts are exact |
| Merging is safe | the merged model writes the same texts, and no output differs by more than 0.05 |
| The original stays | without the adapter the outputs differ by at most 0.0001, and the statistics of the normalisation are unchanged |
| Time | labels and one training together at most 10 hours, projected from the measured speed |

If one is missed, no training is proposed before the cause is known.

## 2. Independence: rules

A recording leaves the training data if its text

- shares eight words in a row with an evaluation set, or
- is the same as an evaluation text of at least three words. Single words such as *tak* are no secret and stay.

No speaker and no video may be in the training part and in the part that chooses the checkpoint. Texts of at least five words that occur in both are removed from training as well (videos are sometimes uploaded twice).

## 3. Wrong labels: rule

**Question:** the 2B model writes the labels. Which check removes most of its mistakes without removing what Nano still has to learn?

| Step | Data with a human text | Never |
|---|---|---|
| Choose the check | 200 recordings from parliament (120 of them the shortest) and 100 sentences of FLEURS, all from the training part | no evaluation set |
| Confirm it | 115 commands of Speech-MASSIVE, its small training part | not used for training, because the licence forbids commercial use |

Checks compared: confidence of the 2B model (at least 0.85, 0.90, 0.95), the same text for two preparations of the sound, agreement with Whisper large-v3 (at most 50%, 20% or 0% different words), and combinations. The videos already come with texts of Whisper large-v3, so its opinion costs nothing.

A label is **useful** if the 2B model is right and Nano is wrong. Agreement between Nano and the 2B model is no candidate: it would remove exactly these.

**Rule:** among all checks that keep at least 60% of the words and 60% of the useful labels, the one with the smallest share of wrong words wins. It replaces the present rule (at most 50% different from Whisper) only if this share is at least a quarter lower, and if it is also lower on the 115 commands.

## 4. Results

| Question | Answer |
|---|---|
| Is the GPU trial ready? | **Yes.** The whole way passed on a CPU. Memory and time on a T4 are still open: that is what the trial measures |
| Do the training data touch the evaluation? | **Hardly, and no longer.** 18 of 20,226 video recordings are removed |
| Does a stricter check of the labels help? | **Not enough.** The present rule stays |

### The rehearsal on a CPU

With real Nano and less of everything: the loss for 4 recordings by heart fell from 1.08 to 0.00, and all 4 texts were exact. The merged model wrote the same texts (largest difference 0.00005). Without the adapter the outputs were identical to the original. The adapter has 45 MB.

### Independence

| | Found | Then |
|---|---:|---|
| Speakers of parliament in training and in the choice of the checkpoint | 0 | |
| Readers of books in training and in the evaluation | 0 | |
| Eight shared words, all sources against five evaluation sets | 0 | |
| Videos with the text of an evaluation command | 6 | removed |
| Videos with a text of the part for the choice | 12 | removed |

20,208 video recordings remain (14.2 h, 14,424 of them with one to three words). The list of 6,436 sentences was made again and has the same SHA-256 as before.

**What this cannot exclude:**

- The data name the video, but not the channel. One person can speak in a training video and in a video for the choice. This does not touch the final comparison.
- Nobody outside Cohere knows whether the evaluation sets were in the training of the 2B model or of Nano. Both sides of our comparison start from the same Nano, so the comparison stays fair; the absolute numbers may be too good.
- **600 of the 1,864 commands have been used already**, to choose the preparation of the sound. The criterion stays as it is. The result will also be reported for the 1,264 commands that Nano has never read.
- The videos for the choice have no human text. There the choice measures closeness to the 2B model; only parliament measures correctness.

### Wrong labels

Share of wrong words in the labels that stay, on 300 recordings with a human text, and on the 115 commands:

| Check | Wrong, 300 | Useful labels kept (of 26) | Wrong, commands | Videos kept |
|---|---:|---:|---:|---:|
| none | 4.62% | 100% | 5.75% | 100% |
| **Whisper at most 50% different (present rule)** | **4.07%** | **100%** | **4.64%** | **91%** |
| Whisper at most 20% different | 4.07% | 96% | 3.98% | 63% |
| confidence at least 0.95 | 3.69% | 100% | 4.73% | 58% |
| two preparations the same | 4.04% | 96% | 5.19% | 98% |
| Whisper 20% and two preparations | 3.65% | 92% | 3.29% | 63% |
| Whisper the same, or two preparations and confidence 0.95 | 3.61% | 96% | 4.30% | 72% |
| Whisper the same | 2.75% | 38%: too few | 2.89% | 58% |

- **The best allowed check is 11% better; the rule asked for 25%.** It would also cost a fifth of the videos.
- **Whisper the same** finds most mistakes, but removes 6 of 10 labels from which Nano could learn.
- A part of the "wrong" words is no mistake of the model: the human texts say *godz* where the speaker says *godzinie*, and some have typing errors.
- The samples are small, above all the 26 useful labels.

**A second measure for speech with a human text.** Parliament, books and sentences come with texts written by people. There a label is used only if the 2B model says the same as the person. In our sample this keeps 193 of 300 recordings and 59% of the words, and every useful label. Books were not measured. This is a proposal for the training and was not part of the rule.

### What the numbers say about the chance of success

| Words wrong | 2B | Nano |
|---|---:|---:|
| Parliament | 6.1% | 6.3% |
| Sentences | 2.1% | 4.2% |
| 115 commands (7 speakers) | 5.8% | 7.3% |

- **In parliament the 2B model has almost nothing to teach.** These recordings protect what Nano can do already, more they cannot.
- Only 26 of 300 recordings have a right label where Nano is wrong. On the videos both models differ in 63 of 180; there the lesson may be.
- This does not raise the estimate of 40% for a success.

## 5. Data for the training, if it is approved

| Source | Hours | Label |
|---|---:|---|
| Videos | about 12.9 of 14.2 | 2B model, at most 50% different from Whisper |
| Parliament, books, sentences | about 12 of 20.4 (books assumed like the others) | 2B model, only if equal to the human text |
| English | 4, all from FLEURS | the same. This avoids a download of 3 GB for VoxPopuli |

## 6. Next

1. The owner runs the notebook on Kaggle. It needs no token and costs nothing.
2. If every limit is met, the full training is proposed, with its own approval.
