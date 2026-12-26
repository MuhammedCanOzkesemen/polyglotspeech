# Nano: GPU trial, clean data, fewer wrong labels

Follows [the feasibility study](polish-finetuning-feasibility.md), whose success criteria stay as they are. **No full training. The product is not changed.**

Status: rules fixed on 26 December 2026, before the first measurement.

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
