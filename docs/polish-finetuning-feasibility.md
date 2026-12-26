# Polish fine-tuning: is it feasible, and which way?

Status: **the rule of section 1 is fixed; the measurements are running.** Nothing is trained.

## 1. Which model should learn? Fixed before the measurement

Two models of the same family and the same licence can learn with the same code:

- **Cohere Transcribe 2 (2B)**, the reference. The goal would be fewer mistakes in short commands. At most 44% to 54% of their wrong words can be repaired by training ([short-commands-result.md](short-commands-result.md)).
- **Cohere Transcribe 2 Nano (0.45B)**, learning from the 2B model. The goal would be a small model for computers without a GPU.

Both transcribe the 360 short commands and 240 longer ones of Speech-MASSIVE validation with the rule of the product, on the same processor.

| Nano is a sensible target if both hold | Reason |
|---|---|
| it makes at least 1.3 times as many mistakes, and the 95% interval over speakers excludes zero | otherwise there is nothing to learn; it could simply be used |
| its median time is at most 0.4 of the time of the 2B model | otherwise a small model brings nothing |

A third set, 240 recordings of public videos, shows how good machine-made labels are. It decides nothing.

**Result: both conditions hold.** On 600 commands Nano gets 16.2% of the words wrong and the 2B model 8.6% (1.9 times as many; difference 5.2 to 10.4 points). Its median time is 0.28 of the time of the 2B model.

**A second question, fixed before its measurement.** On short commands, more than half of the additional mistakes of Nano come from recordings where it writes nothing. Perhaps another preparation of the sound repairs that without training. Four preparations are compared: the product rule, only the speech, a fixed loudness, and both. The starting point for training is the best preparation of Nano. If that one no longer makes 1.3 times as many mistakes as the 2B model, or the interval includes zero, training is not worth it.
