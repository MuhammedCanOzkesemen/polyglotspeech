# Day 4 results: E1 does not replace the base model

Run `results/day4-evaluation-d58fe082f5f4`, Kaggle Tesla T4, code commit `d58fe08`, adapter commit
`ebc69b7`. Method and decision rules: [evaluation-plan.md](evaluation-plan.md). No test split was
used.

## 1. Results

| Data | Base WER | E1 WER | Difference (95% CI), points | Conclusion |
|---|---|---|---|---|
| FLEURS validation (primary) | 17.27% | 16.16% | -1.11 (-2.30 to +0.05) | inconclusive |
| MLS dev (out of domain) | 14.65% | 17.25% | +2.61 (+1.77 to +3.52) | **worse** |

- **FLEURS:** the improvement seen during training is not demonstrated. The interval only just
  contains 0, but the checkpoint was also chosen on this split, which favours E1.
- **MLS:** the loss is clear. It appears for all 4 speakers (+1.9 to +3.2 points) and with blocks of
  5 and 20 segments.
- **Speed is unchanged:** real-time factor 0.058 with batch size 1 and 0.012 with 16 for both
  models; median latency 0.51 s (base) and 0.53 s (E1); peak memory 0.58 and 1.55 GB.

By the rules fixed in advance, no improvement is claimed and **the base model stays in use**.

All numbers were recomputed from the stored transcripts with a separate edit-distance
implementation and a separately written bootstrap. The base model produced the same 338 FLEURS
transcripts as on Day 2.

## 2. Why MLS got worse

`uv run python scripts/analyze_e1_regression.py` reproduces the numbers in this section.

**Decoding loops: 72 of the 423 additional errors (17%).** In 4 MLS segments E1 closes a quotation
over and over (`”””””…`) until the token limit and loses the rest of the speech. The base model
never does this. 240 of the 2,841 FLEURS training transcripts contain quotation marks; the base
model writes none on MLS, E1 writes them in 127 of 512 segments.

**A broad decline: the other 83%.** Without those 4 segments the difference is still +2.18 points.
It is not only a matter of vocabulary, because words that E1 saw often in training got worse too:

| Reference words, substituted or deleted | MLS base | MLS E1 | FLEURS base | FLEURS E1 |
|---|---|---|---|---|
| never seen in FLEURS training | 21.3% | 24.6% | 26.2% | 27.5% |
| seen 1-4 times | 8.6% | 10.1% | 15.2% | 13.2% |
| seen 5 times or more | 4.6% | 6.2% | 7.3% | 7.0% |

On FLEURS, E1 improved on words from its training sentences and not on unseen ones. Together with
the rising validation loss after step 150 (training plan, section 7c), this fits **overfitting to a
narrow training set**: 1,446 sentences, each seen about seven times by step 300 (3.4 epochs, two speakers on average).
This is the most likely explanation, not a proven one: it has not been tested by changing the
training.

Ruled out: a fault in merging the adapter (16.16% here, 16.11% in the training pipeline), a
different environment (none recorded), and number formatting (6 MLS segments contain digits, and
E1 is better on them).

**The analysis tool missed the loops at first.** Its repetition check read normalised text, in
which punctuation is removed. It now also checks the raw output. The stored `compare-*.json` files
come from the pinned version and still show no repetition; WER, CER and intervals are unaffected.

## 3. What next (proposal, not decided)

| | E2: lower learning rate, same data | E3: more varied data |
|---|---|---|
| Addresses | how far the model moves from the base | why it moves in a narrow direction |
| Expected effect | smaller loss on MLS, but probably a smaller gain on FLEURS too | can improve both |
| Cost | one training run, no new code | one training run, a new data loader and data checks |
| Main risk | ends close to the base model | licence, transcript style, mixing ratio |

The rule fixed in advance for an inconclusive FLEURS result was to consider E2. The size of the MLS
loss is new information, and E2 alone cannot add the variety that is missing.

**Step 1: a diagnosis without training.** Evaluate what E1 already produced, on FLEURS validation
and MLS dev: the checkpoints of steps 50, 100 and 200, and the final adapter at 25%, 50% and 75%
strength. This answers E2's question (is there a point with the gain and without the loss?) for
about 20 minutes of GPU time and a small addition to `eval`. The results are for diagnosis only: choosing the best of six on the
same data would again be selection.

**Step 2: E3 with VoxPopuli, not with MLS.** The original plan was to train on MLS Polish. Two
findings speak against it:

- MLS dev would no longer be out of domain, and the check that exposed this problem would be lost.
- MLS transcripts have no casing or punctuation. Training on them would teach the model to drop
  both, which the later language analysis needs.

VoxPopuli Polish (`facebook/voxpopuli`, revision `42f0187`, CC0 plus the European Parliament's legal
notice) has 34,665 training utterances from 108 speakers, with punctuation and casing. In 31,365
of them the raw and the normalised transcript agree after this project's normaliser, so a clean
subset is available. Its weakness: formal parliamentary speech, so it adds speakers and
vocabulary, but not spontaneous speech or dialogue.

Proposed E3, changing only the data: equal numbers of FLEURS and VoxPopuli utterances, quotation
marks removed from the training labels, otherwise E1's settings and the same 445 steps. FLEURS
validation still selects the checkpoint.

**Success, fixed before the run:** FLEURS `better` **and** MLS dev not `worse`, with no decoding
loops. MLS dev has now influenced a decision, so it counts as development data. The final claim of
generality needs unseen data: the MLS test split (4 other speakers), used once at the end together
with the FLEURS test split.
