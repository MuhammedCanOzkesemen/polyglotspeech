# Diagnosis of E1 without training

Status: **prepared, not run**. The variants, the criteria and the reading rules below were fixed
before the run. Nothing is trained and no test split is used.

## 1. Question

E1 did not demonstrably improve FLEURS and got worse on MLS
([evaluation-results.md](evaluation-results.md)). Is there a point between the base model and E1
that has the gain without the loss, or do the two come together?

## 2. What is evaluated

| Model | What it is |
|---|---|
| `base`, `e1` | reference points, run again in the same session |
| `step-50`, `step-100`, `step-200` | E1's checkpoints: less training |
| `scale-25`, `scale-50`, `scale-75` | E1's final adapter (step 300) with 25%, 50% and 75% of the learned weight change |

Data, decoding and statistics are those of day 4 ([evaluation-plan.md](evaluation-plan.md)).
Scaling an adapter is interpolation between the original and the fine-tuned weights, which has
been shown to keep much of the original model's robustness in image classification (Wortsman et
al., 2022). Whether that holds here is what is being tested.

## 3. This is not E2

E2 would train again with a lower learning rate. The variants here only approximate "the model
moves less" and are **not equivalent** to it:

- **Checkpoints** lie on the path of the *high* learning rate (peak 3e-4, reached at about step
  45). They have also seen less data: step 50 is about half an epoch. E2 would see all of it, in
  smaller steps.
- **Scaled adapters** keep the *direction* E1 found and shorten it. They include whatever E1
  overfitted to, only weaker. A lower learning rate can end in a different direction.
- E2 would choose its own checkpoint by validation WER; these variants are fixed.

So a good variant does not prove that E2 would succeed, and the absence of one does not prove that
it would fail. The run shows how gain and loss are related *along E1's path*. That is evidence for
or against E2, at a fraction of its cost.

## 4. Success criteria and reading rules

The criteria are unchanged: FLEURS `better` **and** MLS dev not `worse` **and** no decoding loops
(`polyglotspeech.eval.criteria`). A variant that meets them is still **not adopted**: with six
variants on data that has been used before, one can pass by chance.

| Outcome | Reading | Consequence |
|---|---|---|
| A variant meets all criteria | a usable point exists on E1's path | milder training is worth a run (E2, or a lower rate within E3); any model still needs confirmation on unseen data |
| None does, but one keeps at least half of E1's FLEURS gain (a difference of -0.55 points or lower) with MLS not `worse` | the loss can be reduced faster than the gain | not enough for a claim; use adapter strength as a pre-specified option in the next experiment |
| Neither | gain and loss come together | skip E2; change the data (E3) or the base model |

- "Half" is a judgement, not a statistical limit. It separates a real trade-off from a variant that
  is merely close to the base model: at 25% strength, `inconclusive` on both sets is to be expected.
- If the trend is not monotonic (for example 50% worse than both 25% and 75%), differences of that
  size are noise and are not interpreted.

## 5. Running it

[notebooks/e1_diagnosis.ipynb](../notebooks/e1_diagnosis.ipynb) on Kaggle, one T4, about 25-35
minutes (estimated from day 4). Before using the GPU it proves that the adapter is the published
one and that the checkpoints belong to the same run. A single variant:

```bash
polyglotspeech eval --lang pl --split validation --adapter OWNER/REPO@COMMIT \
  --adapter-path checkpoints/checkpoint-50 --output-dir step-50/fleurs
polyglotspeech eval --lang pl --split validation --adapter OWNER/REPO@COMMIT \
  --adapter-scale 0.5 --output-dir scale-50/fleurs
```

## Reference

M. Wortsman et al. (2022), [*Robust fine-tuning of zero-shot
models*](https://arxiv.org/abs/2109.01903), CVPR.
