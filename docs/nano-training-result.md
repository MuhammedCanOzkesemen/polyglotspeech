# Nano: result of the training

**The training is not a success: three of the eight criteria are missed.** Run by the owner on a free Kaggle T4 in the night to 27 December 2026, commit `dc158fa`, seed 26, 2.8 hours. The product and its models are unchanged.

The [criteria](polish-finetuning-feasibility.md) and [the plan](nano-training-plan.md) were fixed before and are not changed here. [Numbers](../results/nano-training-dc158fa), without texts.

## 1. The table

| | Criterion | Untrained | Trained | Limit | |
|---|---|---:|---:|---|---|
| **1** | **1,864 commands, wrong words** | **1,065 (9.95%)** | **980 (9.15%)** | **at least 10% fewer** | **missed: 8.0% fewer** |
| 2 | 360 short commands | 151 (16.76%) | 116 (12.87%) | not more | met: 23.2% fewer |
| 3 | Nothing written | 1 | 0 | at most 2 more | met |
| 4 | Sentences; books | 6.23%; 6.06% | 5.41%; 6.06% | at most +0.3 points | met |
| 5 | Telephone | 23.58% | 23.21% | at most +0.5 points | met |
| 6 | English | 5.85% | 5.27% | at most +0.3 points | met |
| **7** | **Text for 190 sounds without speech** | **24** | **44** | **at most 2 more** | **missed** |
| **8** | **New loops**; seconds; size | 0.307 s; 939 MB | **4 new**; 0.302 s; 912 MB | none; at most 5% more | **missed by the loops** |

Number 1 needed 958 wrong words or fewer; 22 are missing. The improvement itself is real: the interval is -1.3 to -0.3 points.

**Checked twice.** The [second calculation](../scripts/nano_result_analysis.mjs) starts from the raw rows and shares no code with the first. It gives the same counts for all criteria. The notebook that ran is the one of this repository, cell for cell. Everything below was calculated after the run. It explains, and decides nothing.

## 2. Short commands: a real gain

- 36 commands became better, 12 worse (p = 0.0007), spread over 29 speakers.
- 30 of the 36 are now word for word what the 2B model writes. So this was learned from its labels.
- In the 360 short ones the trained Nano has almost reached the 2B model: 116 and 112 wrong words.
- **Limits:** one run, one seed. The same 360 had helped to choose how Nano hears (both sides use that), so they are not new to the project.

The gain becomes smaller with length:

| Words in the command | Commands | Untrained | Trained | Fewer | 2B |
|---|---:|---:|---:|---:|---:|
| 1 to 3 | 360 | 151 | 116 | 23% | 112 |
| 4 to 5 | 594 | 302 | 253 | 16% | 180 |
| 6 or more | 910 | 612 | 611 | 0% | 454 |

## 3. Sounds without speech

The voice detector stops all 40 empty rooms and 49 of the 150 sounds of people. The other 101 reach the model.

| 25 of each | Reach the model | Text, untrained | Text, trained | New loops |
|---|---:|---:|---:|---:|
| Cough | 14 | 1 | 3 | |
| Sigh | 13 | 3 | 7 | |
| Clearing the throat | 18 | 4 | 8 | 1 |
| Sneeze | 19 | 9 | 14 | |
| Laughter | 24 | 6 | 10 | 3 |
| Sniff | 13 | 1 | 2 | |

- **20 texts are new and none disappeared** (p < 0.00001), in every class. This is no accident.
- About half of the new ones describe a sound (*aha*, *hmm*, *ha ha ha*). The others are words that nobody said, such as *nie* (no), *no* and *cześć* (hello). In a product for commands an invented *nie* does harm.
- The untrained Nano was not good at this either. The 2B model wrote 11 texts for the same sounds in [an earlier run](short-commands-confirmation.md), but on another machine and without the equal loudness, so the numbers cannot be compared exactly.

## 4. The four loops

**All four are texts for sounds without speech, and all four are counted in number 7 as well.** Three are laughter (*ha ha ha*), one is clearing the throat (*nie nie nie*). The rule counts three equal words in a row.

In the 3,670 recordings with speech there is **no new loop**: 5 before, 4 after. The longest answer of the trained model took 1.8 s, so it never ran on without end. Numbers 7 and 8 therefore have one cause, not two. The criterion counts all recordings, so it stays missed.

## 5. Causes

**1. The training had no recording without speech.** That is certain, from the code: a recording needs exactly one piece of speech and a label that is not empty. About 71% of the listed videos have one to three words. So the model saw thousands of short sounds, and each of them had a text. That this caused the new texts is likely, but not proven: no training with silent examples was compared.

**2. Nothing watched over it.** The choice of the checkpoint looked at parliament, videos and English, not at sounds. Whether another checkpoint invents less is unknown. That was a gap in our plan.

**3. Longer commands are in no training source.** Clear gains are where the training had similar recordings: short speech (videos), read sentences and English (both from FLEURS), 10% to 23% fewer wrong words. The telephone, which was not trained, hardly changed. This is not the whole explanation: books were trained too (3.5 hours, 9 readers) and did not improve.

**4. More of the same would not help.** After the first of four checkpoints the score was 0.937, at the end 0.934 (lower is better). The loss fell from 0.09 to 0.05 at the start of the second pass, but new recordings did not profit. That is a sign of learning by heart.

**5. Our measure punishes digits.** The trained model writes numbers as digits more often: in 50 commands instead of 35. *22 marca* for *dwudziestego drugiego marca* counts as two wrong words, although it is right. With equal numbers written as words, for all models alike:

| Wrong words | Untrained | Trained | Fewer (95%) | 2B |
|---|---:|---:|---:|---:|
| As the criterion counts | 1,065 | 980 | 8.0% (3.5 to 12.3) | 746 |
| Numbers as words | 990 | 878 | 11.3% (6.6 to 15.7) | 670 |

So the miss of number 1 comes from the way of counting, by the best estimate. **It stays a miss.** The criterion was fixed with this way of counting, the correction was made by hand after seeing the result, and the interval contains 10%. Numbers 7 and 8 are missed in either case. In longer commands the correction also shows a small gain: 542 to 514 wrong words.

## 6. Decision by the rule, and recommendation

The rule says: *number 1 fails: stop, and publish the negative result.*

**Decided by the owner on 27 December 2026:** the training of Nano ends here. The results are kept, the 2B model stays the reference, and the work goes on with version 0.1.0.

1. **Stop. No second run, and Nano does not go into the product.** The 2B model remains the reference for Polish. It still makes 24% fewer mistakes than the trained Nano, by either way of counting.
2. **Do not loosen the criteria.** The adapter stays in the private output of Kaggle as evidence.
3. **First the product:** the trial with a real microphone and version 0.1 with the 2B model.
4. **A later study would be a new one, not a repair,** and only if a small model is needed, for example for a computer without a GPU. It would need, fixed before: recordings without speech and an empty label in the training, from other people than the test; sounds as a guard in the choice; a count that accepts equal numbers; and **new commands for the decision**, because the 1,864 have now been analysed.

## 7. What was wrong in our plan

- No examples without speech and no guard for them, although invented text was a criterion.
- The effect of digits was not foreseen.
- The table took 73 minutes, not 30 to 50. The whole run was inside the estimate of 2.5 to 3.5 hours.
