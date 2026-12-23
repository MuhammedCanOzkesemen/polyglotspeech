# Day 3 plan: Polish LoRA fine-tuning of Whisper-small

Status: **E1 has run** (section 7c) and was compared with the base model: no demonstrated gain on
FLEURS, worse on MLS ([evaluation-results.md](evaluation-results.md)). That document proposes to
change E3 to VoxPopuli data. The test split is not used anywhere in this plan.

Decisions taken in review: checkpoints on a private Hugging Face Hub repo (option A); E1 on
FLEURS only, E2 only if E1 needs it; MLS Polish first as an independent out-of-domain
evaluation, E3 (MLS training data) decided after those results; the serving choice (CPU INT8
or ZeroGPU) decided after measurements; NLP scope reduced in favour of ASR engineering.

## 1. Measured starting point

| Item | Value | Source |
|---|---|---|
| Baseline, FLEURS pl validation | WER 17.27%, CER 5.36% (338 utterances, 0.84 h) | `results/baseline-validation-36d303948781` |
| FLEURS pl train | 2,841 utterances, 9.18 h, 1,446 sentences, none over 30 s, file 2.08 GB | measured from the pinned revision (text columns only) |
| Train/validation overlap | 0 shared sentence ids, 0 shared transcripts | same |
| Speakers | FLEURS publishes no speaker id; speaker overlap between splits cannot be checked | dataset card |
| MLS Polish (`facebook/multilingual_librispeech`, config `polish`) | train 25,043 / dev 512 / test 520 utterances; CC BY 4.0; not gated | Hugging Face Hub API |

## 2. Goal and success criteria

- Primary metric: corpus WER on FLEURS pl **validation**, same normaliser (v2), same decoding,
  same hardware (Kaggle T4) as the baseline.
- A result counts as an improvement only if the paired bootstrap 95% CI of the WER difference
  (day 4) excludes 0.
- Guard metrics: CER, insertion rate and empty outputs (hallucination or truncation), and an
  **out-of-domain** check on MLS Polish dev (audiobooks). This shows whether gains are more than
  FLEURS domain or recording-setup adaptation.
- English and Turkish keep the unmodified base model (the adapter is loaded only for Polish), so
  they cannot regress.

## 3. Method

- **Model**: `openai/whisper-small` at the pinned revision, frozen. LoRA adapters via `peft` on
  all linear layers of attention and MLP (`q_proj`, `k_proj`, `v_proj`, `out_proj`, `fc1`,
  `fc2`) in encoder and decoder. r = 16, alpha = 32, dropout 0.05 (see "Starting
  hyperparameters" below). The trainable parameter count is printed and recorded.
- **Targets**: FLEURS `raw_transcription` (cased, punctuated), so the model keeps producing
  readable text. Decoder prompt forced to `<|pl|><|transcribe|><|notimestamps|>`. Labels longer
  than the decoder limit are rejected, never truncated (none expected).
- **Regularisation**: SpecAugment through the Whisper config (`apply_spec_augment`, time
  masking with `mask_time_prob` 0.05, no feature masking at first), LoRA dropout and early
  stopping.
- **Optimisation**: AdamW, learning rate 3e-4, linear warm-up over 10% of steps, then linear
  decay; weight decay 0.01, gradient clipping 1.0. Effective batch 32 (4 × 8 accumulation;
  see "GPU memory" below).
  FP16 mixed precision with the base weights in FP32 (the T4 has no bf16). At most 5 epochs
  (≈ 445 optimiser steps).

### GPU memory (smoke test run 1)

The first smoke run passed the step-0 check (WER 23.03%, equal to the Day 2 baseline on the
same 32 rows) and then ran out of memory at the first training step with a micro-batch of 16:
14.51 of 14.56 GiB in use. Whisper pads every input to 30 s, so the encoder always processes
1,500 positions per utterance, and the activations of its 12 layers must be kept for the
backward pass even though the base weights are frozen (LoRA layers in early encoder layers
need the gradients that flow through them). Memory per step is therefore fixed by the
micro-batch size, not by the data.

Options considered:

| Option | Effect | Cost |
|---|---|---|
| Micro-batch 4, accumulation 8 (**chosen**) | about a quarter of the activation memory | slightly lower throughput; 1,500 positions × 4 still keep the T4 busy |
| Micro-batch 8, accumulation 4 | about half | might still not fit, with no measured headroom |
| Gradient checkpointing at 16 | activations recomputed in the backward pass | about 30–40% more compute per step; with PEFT it needs input gradients enabled; more moving parts |
| `auto_find_batch_size` | halves the batch on OOM | rejected: it does not adjust accumulation, so the effective batch would silently change |

With accumulation the update is the mean over the 32 utterances: the trainer divides each
micro-batch's mean loss by 8 (see smoke test run 2 for why this needs a flag with Whisper).
It differs from one batch of 32 only in weighting: each micro-batch's mean counts equally,
instead of each label token, which matters little for FLEURS sentences of similar length; the
random draws of dropout and SpecAugment differ too. Gradient checkpointing stays the fallback
if 4 does not fit. (An earlier version of this section said the trainer normalises by label
tokens across micro-batches; that holds only for models that use `num_items_in_batch`, which
Whisper does not.)

Safeguards: E1 and the smoke config must have identical model, LoRA, SpecAugment, batch and
precision settings (a unit test enforces it), so the smoke test's measured peak memory is E1's;
the smoke test fails above 14 GB; notebooks set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
to avoid fragmentation between generation and training.

The run also printed a warning about a missing `attention_mask`. The encoder ignores it for
inputs of at most 30 s, which is why the step-0 WER matched, but Whisper's SpecAugment uses it
to place time masks within the audio. Without it, with a mean utterance of about 12 s, most
masks would fall on padding. The collator now passes it, as `polyglotspeech eval` already did.

### Smoke test run 2 (commit 8f28906)

The run with micro-batch 4 × 8 completed all 20 steps, resumed in a new process at step 11 and
reproduced the baseline at step 0 (23.03%). The notebook still failed, and reviewing its
outputs found three problems, all confirmed in the transformers 5.27.1 source:

1. **Peak memory not recorded.** `Trainer.log` appends a copy of each entry to the log history
   before calling the callbacks, so the memory value was printed but absent from
   `run_info.json`, and the gate read nothing. The printed peak is **5.48 GB** (tensors;
   `max_memory_allocated`), far below the 14 GB limit. Fixed: the callback writes the value
   into the history entry; a CPU test checks every entry, including those restored on resume.
2. **Loss and gradients 8 times too large.** Whisper's `forward` accepts `**kwargs`, so the
   trainer assumes the model normalises its loss over the accumulated batch
   (`num_items_in_batch`) and does not divide by the accumulation steps. Whisper ignores that
   argument and returns the micro-batch mean. The logged training loss was 5.09 against a
   step-0 validation loss of 0.62 (ratio 8.3), and with `max_grad_norm = 1.0` every step was
   clipped. AdamW is nearly invariant to a constant gradient scale, which is why the run still
   learned, but it was not the configured optimisation. Fixed with
   `accepts_loss_kwargs = False`; a CPU test checks that 2 accumulated micro-batches of one
   give the loss and gradient norm of one batch of two. New smoke gate: the first training loss
   is below twice the step-0 validation loss.
3. **Compiled kernels from the Hub.** transformers 5 depends on `kernels` and by default
   replaces GELU with a CUDA kernel downloaded at run time from `kernels-community/activation`
   (a version tag, not a commit): native code outside `trust_remote_code`, and numerics that
   can change between runs. Both loaders now pass `use_kernels=False`. The Day 2 baseline ran
   with the default; the next smoke run's step-0 gate checks that the baseline does not move,
   and the final comparison re-evaluates the baseline with the same loader.

The Kaggle session ended before the report was downloaded; it was rebuilt without retraining
from the printed log entries in the saved notebook. All eight original gates pass on the
printed values; the new loss-scale gate fails, as expected. Because the optimisation changes,
this run does not validate E1's training dynamics, so the smoke test is repeated at the fixed
commit before E1 (about 10 minutes of the free GPU quota).

### Smoke test run 3 (commit 56b0ed8): passed

All 10 gates passed ([results/smoke-lora-pl-56b0ed820704](../results/smoke-lora-pl-56b0ed820704)),
and an independent review of the raw log history agrees:

| Check | Run 3 | Note |
|---|---|---|
| Step-0 validation WER, 32 rows | 23.03% (140 / 608 words) | equal to the Day 2 baseline: disabling Hub kernels did not move it; eval loss 0.6163 as in run 2 |
| First training loss (step 2) | 0.6366 | run 2 logged 5.093 = 8 × 0.6366: confirms the accumulation diagnosis exactly |
| Gradient norm (step 2) | 0.669, all steps 0.57–0.74 | run 2: 5.381 = 8 × 0.67; clipping at 1.0 is no longer active |
| Peak GPU memory | 5.48 GB of 15 GB, in every log entry | includes evaluation with batch 16 |
| Resume | steps 12–20 continue the learning-rate schedule; session 1's entries restored | evaluation not repeated |
| Throughput | about 4.5–5 s per optimiser step (32 utterances); 14 s per 32-utterance evaluation | |

The WER at steps 10 and 20 (20.39%, 21.38%) is on 32 utterances, a difference of 6 words: noise,
not a result.

### Best checkpoint versus the untrained model (code review)

The review asked what is published if no checkpoint beats the untrained model. In
transformers 5.27.1 the step-0 evaluation (`eval_on_start`) does not take part in best-model
selection (it calls `_evaluate` without `_determine_best_metric`), so the trainer's best
checkpoint is the best *fine-tuned* one and always exists, even when it is worse than the base
model; that checkpoint is loaded at the end. The first fix assumed the opposite and a new CI
test caught it. Since `74129ae`, `finish_run` compares the best checkpoint's validation WER
with step 0's from the log history and saves and uploads the adapter only if it is strictly
lower. Otherwise the run record (`adapter/run_info.json`, with `step0_wer`, `best_metric_wer`,
`best_checkpoint`, `adapter_saved`) states that the base model stays best: a valid result, not
an error. A parametrised CPU test covers worse, tied and better checkpoints.

A second review found that `74129ae` still published the adapter when the step-0 WER was
missing, claiming a benefit the run never measured. Since `be80699` a run has one of three
outcomes (`outcome` in the run record): `improved` (adapter saved), `not_improved` and
`not_compared` (step 0 or a best checkpoint missing; `improved_on_step_0` is null); only
`improved` saves the adapter. The CLI evaluates step 0 on every fresh run and a resumed run
restores it from its checkpoint, so `not_compared` is a safeguard, covered by a regression test
that trains without a step-0 evaluation.

E1 pins `be80699`: the smoke-validated training code (`56b0ed8`) plus these end-of-run changes.
The smoke test is not repeated for them. The changes run after training, in Python and peft's
`save_pretrained` (which the smoke run already exercised), and CI tests it with the real
transformers and peft; a GPU rerun would only exercise the branch that smoke runs already
take, the one that saves the adapter.

### Starting hyperparameters (review point 1)

The first draft used r = 32 with learning rate 5e-4. On 9 h of audio (1,446 distinct
sentences, each read about twice) that is the aggressive end of the usual range:

- r = 32 on all linear layers adds about 13.0 M trainable parameters (5.4% of the 242 M; per
  layer r × (inputs + outputs), summed over 12 encoder and 12 decoder layers). The
  adapter's capacity is not the bottleneck with this little data; memorising the 1,446 sentences
  is the risk.
- With LoRA's scaling alpha / r fixed at 2, the size of an update grows with the learning rate.
  5e-4 with FP16 risks early loss spikes, which early stopping cannot undo once the best
  checkpoint is past.

E1 therefore starts with **r = 16, alpha = 32 (same scaling 2), learning rate 3e-4** with
10% warm-up. Reasoning: half the trainable parameters (about 6.5 M, 2.7%), a step size in the middle
of the range commonly used for Whisper LoRA, and warm-up to protect the first steps. The main
guard against overfitting remains early stopping on validation WER, evaluated every 50 steps.
E2, if needed, changes one thing: the learning rate (1e-4 if E1 is unstable or overfits within
the first epoch; 5e-4 if validation WER is still falling when E1 ends).
- **Evaluation during training**: every 50 steps, greedy decoding on the full validation split
  with the project's normaliser and metrics (the same code as `polyglotspeech eval`).
- **Model selection / early stopping**: best validation WER; stop after 3 evaluations without
  improvement. At most 3 configurations in total (protects the validation set from
  over-selection), each recorded, including failures.
- **Framework**: `transformers.Seq2SeqTrainer` with `EarlyStoppingCallback`. Checkpointing,
  resume and RNG-state restoration are well tested there, and writing our own loop would add
  risk without benefit. New dependencies `peft` and `accelerate` go into a separate `train`
  extra, are locked, and are audited in CI like the others.

## 4. Reproducibility

- One committed config file per experiment (`configs/*.toml`, read with the standard library's
  `tomllib`): model revision, dataset revision, hyperparameters, seed.
- Seed fixed for Python, NumPy, PyTorch and the data order. Every run writes the resolved config,
  installed commit (verified as in the evaluation notebook), package versions and GPU name.
- Training logic lives in `src/polyglotspeech/train/`; the Kaggle notebook only installs a pinned
  commit and calls `polyglotspeech train --config ...`.
- Expected nondeterminism: cuDNN kernels in FP16 can make two runs differ slightly. Results are
  compared with confidence intervals, not single digits.

## 5. Persistent checkpoints and resume

Decision: **option A**. The options considered:

| | A. Hugging Face Hub private model repo | B. Kaggle notebook versions |
|---|---|---|
| How | Each checkpoint (adapter, optimiser, scheduler, RNG state; ≈ 100 MB) is pushed to a private repo; on start, the latest one is downloaded and training resumes | Run with *Save & Run All*; `/kaggle/working` is kept as the version's output; a later run attaches that output as input to resume |
| Survives | Session loss, browser closing, switching to Colab | Session loss; Kaggle only |
| Needs | A fine-grained HF write token for that one repo, stored as a Kaggle Secret | Nothing extra |
| Later use | The adapter is already on the Hub for the demo (day 7–8) | Must be uploaded later |

A works across Kaggle and Colab and is needed for the demo anyway. Both are free.

Implementation (`src/polyglotspeech/train/hub.py`, review point 2):

- The trainer writes each checkpoint: LoRA adapter, optimizer, learning-rate scheduler, gradient
  scaler (FP16), RNG states of Python, NumPy, PyTorch and CUDA, trainer state and training
  arguments. A callback uploads it to `checkpoints/checkpoint-<step>/` before training goes on.
- `restore_callback_states_from_checkpoint=True`, so early stopping's patience counter is
  restored as well (transformers' default is False).
- transformers records the best checkpoint as an absolute local path and silently drops it on
  resume if that path does not exist. On resume the latest **and** the best checkpoint are
  downloaded and the recorded path is rewritten, so best-model selection survives a new machine.
- A CPU unit test stops a tiny Whisper after 2 steps, resumes from the (fake) Hub in a new
  output directory and checks that the losses of steps 3 and 4 equal an uninterrupted run.

Token (review point 5): a fine-grained Hugging Face token with write access to the two private
model repositories only (E1 and smoke), stored as the Kaggle Secret `HF_TOKEN`. It is read from
the environment by `huggingface_hub`, never printed and never written to files.

## 6. Tests

CI (no downloads, no GPU):

- Label and prompt construction, the collator (padding, `-100` masking, rejection of audio over
  30 s and over-long labels), strict config parsing.
- Hub persistence with an in-memory fake: upload, latest and best checkpoint download, path
  rewrite, incomplete or missing checkpoints.
- End-to-end: a tiny randomly initialised Whisper trains with LoRA on CPU, stops at step 2,
  resumes from the fake Hub and reproduces the uninterrupted run's losses.

GPU smoke test on Kaggle before E1 (review point 4, `configs/smoke_lora_pl.toml`): the real
Whisper-small, 320 training utterances, 20 steps, evaluation on 32 validation utterances. It
records peak GPU memory, losses and validation WER, stops at step 10, and resumes from the Hub
in a **new Python process** with an empty output directory.

E1 starts only if all gates pass. The gates check mechanics, not learning:

- the resumed run continues at step 11 and evaluation is not repeated on resume;
- losses and gradient norms are finite, and no loss exceeds twice the first (divergence);
- the step-0 validation WER matches the Day 2 baseline on the same 32 rows within 3 points.
  LoRA starts as the identity (its B matrices are zero), so step 0 *is* the baseline model; a
  bug in labels, the prompt or the metric would show up as a mismatch;
- peak GPU memory is recorded in every log entry and stays below 14 GB of the T4's 15 GB;
- the first training loss is below twice the step-0 validation loss (same labels and loss;
  a gradient-accumulation scaling bug shows up as a factor of the accumulation steps).

A falling loss is **not** a gate (review feedback, agreed): over 20 steps the logged loss
averages only 2 steps of different sentences, with SpecAugment, LoRA dropout and warm-up, so
it can rise by chance. It is reported for review. Whether training improves the model is
measured by E1's validation WER, which is the actual experiment.

E1 also evaluates at step 0 on the full validation split, which re-measures the baseline with
the training pipeline (expected: 17.27% up to FP16 noise and the kernel change above).

## 7. Experiments (in order, stop early if the answer is clear)

1. **E1**: LoRA on FLEURS pl train (config above).
2. **E2** (only if E1 requires it): one change, the learning rate (see section 3).
3. **E3** (decided after the MLS out-of-domain results): add MLS Polish train data (subset,
   CC BY 4.0) to test whether more and different data, rather than more tuning, gives a robust
   gain on FLEURS validation and MLS dev.

## 7a. Significance testing (day 4, review point 3)

FLEURS has several recordings of the same sentence (338 validation utterances, 143 sentences),
so utterances are not independent. The comparison uses a **paired cluster bootstrap**: resample
sentence ids with replacement, take all recordings of each drawn sentence for **both** systems,
and recompute the corpus WER difference (errors / reference words) per replicate. The 95% CI is
the percentile interval of 10,000 replicates with a fixed seed. An utterance-level bootstrap
would understate the uncertainty.

## 7b. Running E1

[notebooks/train_e1.ipynb](../notebooks/train_e1.ipynb) installs `be80699`, trains with
`configs/e1_lora_pl.toml` on one T4 and writes `e1-report.zip`. It resumes from the Hub when
the repository has checkpoints from an interrupted session, and stops if the run is already
complete (`adapter/run_info.json` exists) instead of training again.

Estimated time, from smoke run 3: 2,841 utterances / 32 ≈ 89 steps per epoch, at most 5 epochs
≈ 445 steps × 4.5–5 s ≈ 35 min of training; 10 evaluations (steps 0, 50, …, 400 and the end) of
338 utterances at about 2.5 min each ≈ 25 min; installation, downloads and uploads ≈ 5–10 min.
**About 65–75 minutes**, less if early stopping ends the run; well within Kaggle's 12-hour
session and free weekly GPU quota. No paid service is needed.

The notebook should run as a Kaggle **Save Version → Save & Run All (Commit)**: the run then
continues without an open browser, and the files in `/kaggle/working` (the report) are kept with
the version, which avoids losing the report as in smoke run 2.

Reported checks (mechanics, as in the smoke test): peak memory recorded and below 14 GB, finite
losses, first training loss within 2× the step-0 validation loss, step-0 WER on the full
validation split within 1 point of the Day 2 baseline (17.27%, tolerance agreed in review),
best checkpoint recorded. The outcome is reported, not gated: the step-0 and best validation
WER, whether an adapter was saved, and the difference from the baseline. Whether the difference
is significant is decided by the day-4 bootstrap.

## 7c. E1 result

Run `results/e1-lora-pl-be8069939ee0` (commit `be80699`, one T4, 445 steps, 63.4 minutes including
evaluations, peak memory 5.59 GB). All 6 mechanical checks passed. The error counts below are
recomputed from the logged WER and the 5,936 reference words:

| Step | Word errors | WER | CER | Insertion rate | Validation loss |
|---|---|---|---|---|---|
| 0 | 1,024 | 17.25% | 5.36% | 2.38% | 0.5933 |
| 50 | 1,000 | 16.85% | 4.86% | 1.89% | 0.3098 |
| 100 | 988 | 16.64% | 4.91% | 2.11% | 0.3015 |
| 150 | 984 | 16.58% | 5.19% | 2.31% | 0.2988 |
| 200 | 983 | 16.56% | 4.93% | 2.11% | 0.3076 |
| 250 | 981 | 16.53% | 5.10% | 2.06% | 0.3016 |
| **300** | **956** | **16.11%** | **4.82%** | **1.48%** | **0.3070** |
| 350 | 968 | 16.31% | 4.96% | 1.70% | 0.3124 |
| 400 | 976 | 16.44% | 4.85% | 1.74% | 0.3144 |
| 445 | 966 | 16.27% | 4.82% | 1.72% | 0.3136 |

What it shows, and what it does not:

- Outcome `improved`: checkpoint 300 makes 68 fewer word errors than step 0 (-1.15 points, -6.6%
  relative). Against the Day 2 baseline of 17.27% the difference is -1.16 points.
- Every checkpoint is below step 0, and insertions fell, so there is no sign of hallucination.
- Step 300 is probably a slightly lucky pick: checkpoints 350 to 445 average 16.34%. This is the
  selection effect that makes the best validation WER optimistic.
- The validation loss is lowest at step 150 and then rises a little, while the training loss keeps
  falling to about 0.06: mild overfitting to 1,446 training sentences. More epochs of the same
  data are unlikely to help; more varied data (E3) is the more promising direction.
- Whether the gain is significant, and whether it holds outside FLEURS, was tested on day 4: it is
  not demonstrated, and MLS got worse ([evaluation-results.md](evaluation-results.md)).

## 8. Risks

| Risk | Mitigation |
|---|---|
| Overfitting: 1,446 sentences, each read about twice | SpecAugment, LoRA dropout, early stopping on validation WER |
| Gains are FLEURS domain adaptation only | MLS dev out-of-domain check; optional E3 |
| Over-selection on a small validation set (338 utterances, 143 sentences) | ≤ 3 configurations, bootstrap CIs, test used once at the end |
| Hidden speaker overlap with validation (not checkable) | Report it as a limitation; MLS check is speaker-independent of FLEURS |
| Hallucination or repetition after fine-tuning | Track insertion rate and very long outputs per checkpoint |
| FP16 instability | Loss scaling (default), gradient clipping 1.0, monitor NaN and stop |
| Validation WER is optimistic: it drives both early stopping and checkpoint selection | Report it as selection WER; the test split, used once at the end, gives the unbiased number |
| Kaggle session ends during E1 | Run as a committed version; checkpoints every 50 steps on the Hub; the notebook resumes |
| A Hub upload fails | The run stops with an error; rerunning resumes from the last uploaded checkpoint |
| Repetition loops make evaluation slow (up to 448 tokens per utterance) | Generation limit 448; insertion rate and empty outputs per evaluation |
| Forgetting of punctuation or casing | Train on raw transcripts; inspect samples |
