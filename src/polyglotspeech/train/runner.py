"""LoRA fine-tuning of Whisper with ``transformers.Seq2SeqTrainer``.

Needs the optional ``train`` extra. The trainer handles checkpoint contents and resumption
(adapter, optimizer, scheduler, gradient scaler, RNG states, trainer and callback state);
this module adds LoRA, SpecAugment, validation WER with the project's own normaliser and
metrics, Hub persistence and early stopping on validation WER.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

from polyglotspeech.data.fleurs import FleursSample
from polyglotspeech.eval.metrics import ErrorCounts, char_errors, total, word_errors
from polyglotspeech.languages import Language, get_spec
from polyglotspeech.text import NORMALIZER_VERSION, normalize
from polyglotspeech.train.collator import IGNORE_INDEX, WhisperCollator
from polyglotspeech.train.config import TrainConfig
from polyglotspeech.train.hub import HubApi, upload_checkpoint

logger = logging.getLogger(__name__)

ADAPTER_DIR = "adapter"
RUN_INFO_FILE = "run_info.json"
# Greedy decoding with the decoder limit used for evaluation (see asr.whisper).
GENERATION_MAX_LENGTH = 448
# Log entry key for peak GPU memory in GB (see GpuMemoryLog).
GPU_PEAK_MEMORY_KEY = "gpu_peak_memory_gb"


def peak_gpu_memory_gb() -> float | None:
    """Peak GPU memory allocated by tensors in this process, or None without CUDA."""
    import torch

    if not torch.cuda.is_available():
        return None
    return float(round(torch.cuda.max_memory_allocated() / 1e9, 3))


def load_base_model(config: TrainConfig) -> tuple[Any, Any]:  # pragma: no cover (downloads)
    """Load the pinned base model in FP32 (mixed precision is handled by the trainer)."""
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    spec = config.base_model
    processor = WhisperProcessor.from_pretrained(
        spec.repo_id, revision=spec.revision, trust_remote_code=False
    )
    model = WhisperForConditionalGeneration.from_pretrained(
        spec.repo_id,
        revision=spec.revision,
        dtype=torch.float32,
        use_safetensors=True,
        trust_remote_code=False,
        # transformers 5 otherwise downloads and runs compiled kernels from the Hub (e.g.
        # kernels-community/activation for GELU), not pinned to a commit: unreviewed
        # native code, and numerics that can change between runs.
        use_kernels=False,
    )
    return model, processor


def apply_lora(model: Any, config: TrainConfig) -> Any:
    """Configure SpecAugment and generation, freeze the base model and add LoRA adapters."""
    from peft import LoraConfig, get_peft_model

    model.config.apply_spec_augment = (
        config.spec_augment.mask_time_prob > 0 or config.spec_augment.mask_feature_prob > 0
    )
    model.config.mask_time_prob = config.spec_augment.mask_time_prob
    model.config.mask_feature_prob = config.spec_augment.mask_feature_prob
    model.generation_config.language = get_spec(config.language).whisper_language
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None
    model.config.use_cache = False  # caching is useless while training
    # Whisper's forward takes **kwargs, so the trainer would assume that it normalises the loss
    # over the whole accumulated batch (num_items_in_batch) and skip dividing it by the number
    # of accumulation steps. Whisper ignores num_items_in_batch and returns the micro-batch
    # mean: loss and gradients would be gradient_accumulation_steps times too large, and
    # max_grad_norm would clip every step. With this flag the trainer divides each micro-batch
    # mean by the number of accumulation steps, which is the mean over the effective batch.
    model.accepts_loss_kwargs = False

    lora = LoraConfig(
        r=config.lora.r,
        lora_alpha=config.lora.alpha,
        lora_dropout=config.lora.dropout,
        target_modules=list(config.lora.target_modules),
        bias="none",
    )
    return get_peft_model(model, lora)


def trainable_parameters(model: Any) -> tuple[int, int]:
    """Numbers of trainable and total parameters."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, sum(p.numel() for p in model.parameters())


def make_compute_metrics(tokenizer: Any, language: Language) -> Any:
    """Validation metrics from generated ids, scored like ``polyglotspeech eval``."""

    def compute_metrics(prediction: Any) -> dict[str, float]:
        import numpy as np

        predictions = np.where(
            prediction.predictions == IGNORE_INDEX, tokenizer.pad_token_id, prediction.predictions
        )
        labels = np.where(
            prediction.label_ids == IGNORE_INDEX, tokenizer.pad_token_id, prediction.label_ids
        )
        hypotheses = tokenizer.batch_decode(predictions, skip_special_tokens=True)
        references = tokenizer.batch_decode(labels, skip_special_tokens=True)
        words: list[ErrorCounts] = []
        chars: list[ErrorCounts] = []
        empty = 0
        for reference, hypothesis in zip(references, hypotheses, strict=True):
            ref = normalize(reference, language)
            hyp = normalize(hypothesis, language)
            empty += not hyp
            words.append(word_errors(ref, hyp))
            chars.append(char_errors(ref, hyp))
        word_total, char_total = total(words), total(chars)
        return {
            "wer": word_total.error_rate,
            "cer": char_total.error_rate,
            "insertion_rate": word_total.insertions / word_total.reference_length,
            "empty_hypotheses": float(empty),
        }

    return compute_metrics


def _callbacks(api: HubApi | None, config: TrainConfig, stop_after_step: int | None) -> list[Any]:
    """Trainer callbacks, defined here so ``transformers`` is imported only when training."""
    from transformers import EarlyStoppingCallback, TrainerCallback

    # Subclassing TrainerCallback is an error where transformers is not installed (it is then
    # Any) and fine where it is (CI); "unused-ignore" keeps both mypy runs clean.

    class HubCheckpointSync(TrainerCallback):  # type: ignore[misc, unused-ignore]  # see above
        """Uploads each checkpoint right after the trainer has written it."""

        def on_save(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            if api is not None and state.is_world_process_zero:
                upload_checkpoint(
                    api, config.hub_repo, Path(args.output_dir) / f"checkpoint-{state.global_step}"
                )
            return control

    class GpuMemoryLog(TrainerCallback):  # type: ignore[misc, unused-ignore]  # see above
        """Adds peak GPU memory to every log entry, printed and recorded."""

        def on_log(self, args: Any, state: Any, control: Any, logs: Any = None, **kw: Any) -> Any:
            peak = peak_gpu_memory_gb()
            if peak is not None and logs is not None:
                logs[GPU_PEAK_MEMORY_KEY] = peak  # what the progress callback prints
                # The trainer appends a copy of `logs` to the history before calling on_log,
                # so changing `logs` alone would print the value without recording it.
                if state.log_history and state.log_history[-1].get("step") == state.global_step:
                    state.log_history[-1][GPU_PEAK_MEMORY_KEY] = peak
            return control

    class StopAfterStep(TrainerCallback):  # type: ignore[misc, unused-ignore]  # see above
        """Saves and stops at a given step, to test resumption in a new session."""

        def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            if stop_after_step is not None and state.global_step >= stop_after_step:
                control.should_save = True
                control.should_training_stop = True
            return control

    return [
        EarlyStoppingCallback(early_stopping_patience=config.evaluation.early_stopping_patience),
        HubCheckpointSync(),
        GpuMemoryLog(),
        StopAfterStep(),
    ]


def build_trainer(
    config: TrainConfig,
    model: Any,
    processor: Any,
    train_dataset: Sequence[FleursSample],
    eval_dataset: Sequence[FleursSample],
    output_dir: Path,
    api: HubApi | None,
    stop_after_step: int | None = None,
    use_cpu: bool = False,
    evaluate_at_start: bool = False,
) -> Any:
    """Create a ``Seq2SeqTrainer`` for a model that already has LoRA adapters.

    ``evaluate_at_start`` scores the untrained model at step 0. LoRA starts as an identity
    (its B matrices are zero), so this is the baseline measured by the training pipeline. Pass
    it only for a fresh run: transformers would repeat the evaluation when resuming, and early
    stopping would count the repeated, non-improving score against its patience.
    """
    from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments

    optim, evaluation = config.optimization, config.evaluation
    args = Seq2SeqTrainingArguments(
        output_dir=str(output_dir),
        seed=config.seed,
        data_seed=config.seed,
        per_device_train_batch_size=optim.per_device_train_batch_size,
        gradient_accumulation_steps=optim.gradient_accumulation_steps,
        per_device_eval_batch_size=evaluation.per_device_eval_batch_size,
        learning_rate=optim.learning_rate,
        lr_scheduler_type="linear",
        warmup_steps=optim.warmup_ratio,  # a float in [0, 1) is a ratio in transformers 5
        weight_decay=optim.weight_decay,
        max_grad_norm=optim.max_grad_norm,
        num_train_epochs=optim.num_train_epochs,
        max_steps=optim.max_steps if optim.max_steps is not None else -1,
        fp16=optim.fp16,
        eval_strategy="steps",
        eval_steps=evaluation.eval_steps,
        save_strategy="steps",
        save_steps=evaluation.eval_steps,
        logging_steps=max(1, evaluation.eval_steps // 5),
        eval_on_start=evaluate_at_start,
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        # Early stopping's patience counter is part of the checkpoint; restore it on resume.
        restore_callback_states_from_checkpoint=True,
        predict_with_generate=True,
        generation_max_length=GENERATION_MAX_LENGTH,
        generation_num_beams=1,
        remove_unused_columns=False,  # items are FleursSample objects, not dicts
        label_names=["labels"],
        report_to=[],
        use_cpu=use_cpu,
    )
    if args.n_gpu > 1:
        # The trainer would use DataParallel and silently multiply the effective batch size.
        raise ValueError(
            f"{args.n_gpu} GPUs are visible; the configured batch size assumes one. "
            "Set CUDA_VISIBLE_DEVICES=0."
        )
    collator = WhisperCollator(processor, config.language, model.config.decoder_start_token_id)
    return Seq2SeqTrainer(
        model=model,
        args=args,
        # PyTorch's DataLoader accepts any map-style sequence (__getitem__ and __len__); the
        # annotations ask for torch.utils.data.Dataset, which the data module does not import.
        train_dataset=cast("Any", train_dataset),
        eval_dataset=cast("Any", eval_dataset),
        data_collator=collator,
        compute_metrics=make_compute_metrics(processor.tokenizer, config.language),
        callbacks=_callbacks(api, config, stop_after_step),
    )


def step_zero_wer(log_history: Sequence[dict[str, Any]]) -> float | None:
    """Validation WER of the untrained model (step 0), if it was evaluated."""
    return next((e["eval_wer"] for e in log_history if e["step"] == 0 and "eval_wer" in e), None)


def finish_run(
    trainer: Any,
    config: TrainConfig,
    output_dir: Path,
    environment: dict[str, Any],
    api: HubApi | None,
) -> Path:
    """Save the run record, and the best adapter if it beats the untrained model.

    The trainer selects (and loads at the end) the best *saved* checkpoint; it does not count
    the step-0 evaluation, which has no checkpoint. Its best can therefore be worse than the
    base model. The adapter is saved and published only if its validation WER is strictly
    below step 0's; otherwise the run record says that no checkpoint improved on the base
    model, which is a valid experimental result, not an error.
    """
    adapter_dir = output_dir / ADAPTER_DIR
    adapter_dir.mkdir(parents=True, exist_ok=True)
    state = trainer.state
    best = Path(state.best_model_checkpoint).name if state.best_model_checkpoint else None
    baseline = step_zero_wer(state.log_history)
    improved = best is not None and (baseline is None or state.best_metric < baseline)
    if improved:
        trainer.model.save_pretrained(str(adapter_dir))  # the best checkpoint, loaded at the end
    info = {
        "config": config.to_dict(),
        "normalizer_version": NORMALIZER_VERSION,
        "environment": environment,
        "step0_wer": baseline,
        "best_metric_wer": state.best_metric,
        "best_checkpoint": best,
        "improved_on_step_0": improved,
        "adapter_saved": improved,
        "global_step": state.global_step,
        "log_history": state.log_history,
    }
    (adapter_dir / RUN_INFO_FILE).write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    if api is not None:
        message = (
            f"Best adapter of {config.name} ({best}, validation WER {state.best_metric})"
            if improved
            else f"Run record of {config.name}: no checkpoint improved on step 0 "
            f"(validation WER {baseline}; best checkpoint {best}: {state.best_metric}); no adapter"
        )
        api.upload_folder(
            repo_id=config.hub_repo,
            repo_type="model",
            folder_path=str(adapter_dir),
            path_in_repo=ADAPTER_DIR,
            commit_message=message,
        )
    return adapter_dir


def _percent(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2%}"


def describe_outcome(run_info: Path, hub_repo: str) -> str:
    """One line on what a finished run produced, from its run record."""
    info = json.loads(run_info.read_text(encoding="utf-8"))
    best = f"{info['best_checkpoint']}, validation WER {_percent(info['best_metric_wer'])}"
    if info["adapter_saved"]:
        return (
            f"Best adapter: {best} (step 0: {_percent(info['step0_wer'])}); uploaded to {hub_repo}"
        )
    return (
        f"No checkpoint improved on step 0 ({_percent(info['step0_wer'])}; best {best}); "
        f"run record uploaded to {hub_repo}, no adapter saved"
    )
