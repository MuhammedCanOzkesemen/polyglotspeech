# Diagnosis of E1 without training

Status: **run on 22 December 2026; result in section 6**. Sections 1 to 5 were fixed before the run
and are unchanged. Nothing was trained and no test split was used.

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

## 6. Result

Run `results/e1-diagnosis-4aeb05d04430`, Kaggle Tesla T4, code commit `4aeb05d`, adapter commit
`ebc69b7`. Difference in WER to the base model (17.27% on FLEURS, 14.65% on MLS), in points with 95%
intervals:

| Model | FLEURS validation | MLS dev | Loops | Criteria met |
|---|---|---|---|---|
| `step-50` | -0.42 (-1.51 to +0.61) inconclusive | +3.28 (+2.22 to +4.40) worse | 16 | no |
| `step-100` | -0.54 (-1.63 to +0.47) inconclusive | +3.43 (+2.42 to +4.48) worse | 17 | no |
| `step-200` | -0.88 (-2.04 to +0.25) inconclusive | +6.56 (+4.99 to +8.22) worse | 41 | no |
| **`scale-25`** | **-1.21 (-1.79 to -0.66) better** | **-0.20 (-0.61 to +0.20) inconclusive** | **0** | **yes** |
| `scale-50` | -1.89 (-2.88 to -0.93) better | +0.55 (+0.04 to +1.08) worse | 1 | no |
| `scale-75` | -1.67 (-2.78 to -0.59) better | +1.61 (+0.89 to +2.35) worse | 6 | no |
| `e1` (100%) | -1.11 (-2.30 to +0.05) inconclusive | +2.61 (+1.77 to +3.52) worse | 4 | no |

**By the rules in section 4 the first row of the table applies: a usable point exists on E1's path.**
At 25% strength the model makes 72 fewer errors on FLEURS (16.05% WER, 7% fewer errors), and the
interval on MLS rules out a loss of more than 0.2 points. No variant is adopted.

What the run shows:

- **Strength matters, not the number of steps.** Every checkpoint is clearly worse on MLS, already
  after 50 steps (about half an epoch). Stopping E1 earlier would not have prevented the loss. That
  fits a learning rate that is too high, but does not prove it.
- **The loss on MLS grows steadily with strength** (-0.20, +0.55, +1.61, +2.61). The gain on FLEURS
  does not (-1.21, -1.89, -1.67, -1.11). Differences between neighbouring strengths on FLEURS are not
  demonstrated, so the run does not show which strength is best there.
- **The loops come with a habit.** The base model and `scale-25` write no quotation marks on MLS,
  `scale-50` does in 66 and `step-200` in 209 of 512 segments. All looping models have picked it up.

What it does not show:

- **It is not a final result.** The adapter was selected on FLEURS validation (step 300) and
  `scale-25` is one of six variants on the same data. The gain is not explained by the number of
  variants alone: with intervals that hold for all seven models at once it is still
  -1.95 to -0.47 points. The selection of the checkpoint is not covered by that correction. Only unseen
  data can confirm the size of the gain.
- **MLS did not improve.** Most of the -0.20 points comes from one of the 4 speakers.
- **It says nothing certain about E2** (section 3).

The prediction in section 4 that 25% would be `inconclusive` on both sets was wrong. The gain is
small, but so consistent across sentences (54 better, 23 worse, 66 unchanged) that its interval is
narrow.

**Consequence.** The rules make milder training worth a run, but E2 and E3 stay postponed (decision
of 22 December 2026). Whisper-small at 16.05% is about twice the proposed Polish target of 8%, and the
adapter fits only Whisper-small. The base model comes first ([quality-roadmap.md](quality-roadmap.md),
experiment B). For any later fine-tuning two lessons remain: a lower learning rate, and adapter strength
as an option that is fixed beforehand and selected on validation.

**Verification.** All error counts were recomputed from the stored transcripts with a separate
edit-distance implementation, and all intervals with a separately written bootstrap; they agree within
0.05 points. The loops were counted independently. Base model and E1 wrote exactly the transcripts of
day 4 (338 of 338 and 512 of 512).

## Reference

M. Wortsman et al. (2022), [*Robust fine-tuning of zero-shot
models*](https://arxiv.org/abs/2109.01903), CVPR.
