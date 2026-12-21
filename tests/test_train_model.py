"""Training tests with a tiny randomly initialised Whisper on CPU.

They need the ``train`` extra (PyTorch, transformers, peft) and run in CI; they are skipped on
machines without it. No network access: the model is built from a config and the tokenizer is
a small fake with Whisper's special-token layout.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("peft")

from polyglotspeech.data.fleurs import FleursSample  # noqa: E402
from polyglotspeech.languages import Language  # noqa: E402
from polyglotspeech.train import runner  # noqa: E402
from polyglotspeech.train.collator import IGNORE_INDEX, MAX_LABEL_TOKENS, WhisperCollator  # noqa: E402
from polyglotspeech.train.config import TrainConfig, load_config  # noqa: E402
from polyglotspeech.train.hub import download_for_resume  # noqa: E402
from tests.fakes import REPO, FakeHub  # noqa: E402

CONFIGS = Path(__file__).resolve().parents[1] / "configs"

# Whisper's special-token layout, with small ids.
EOT, SOT, PL, TRANSCRIBE, NO_TIMESTAMPS, TRANSLATE = 1, 2, 3, 4, 5, 6
_LETTERS = "abcdefghijklmnopqrstuvwxyz "
_FIRST_TEXT_ID = 10
VOCAB_SIZE = 64


class FakeTokenizer:
    """Character tokenizer that prepends Whisper's prompt tokens like the real one."""

    pad_token_id = EOT

    def __init__(self) -> None:
        self.prefix: dict[str, Any] = {}

    def set_prefix_tokens(self, **kwargs: Any) -> None:
        self.prefix = kwargs

    def __call__(self, text: str) -> SimpleNamespace:
        body = [_FIRST_TEXT_ID + _LETTERS.index(c) for c in text.lower() if c in _LETTERS]
        return SimpleNamespace(input_ids=[SOT, PL, TRANSCRIBE, NO_TIMESTAMPS, *body, EOT])

    def batch_decode(self, rows: Any, skip_special_tokens: bool) -> list[str]:
        assert skip_special_tokens
        texts = []
        for row in rows:
            ids = [int(i) for i in row if int(i) >= _FIRST_TEXT_ID]
            texts.append("".join(_LETTERS[(i - _FIRST_TEXT_ID) % len(_LETTERS)] for i in ids))
        return texts


def _processor() -> SimpleNamespace:
    return SimpleNamespace(
        feature_extractor=transformers.WhisperFeatureExtractor(), tokenizer=FakeTokenizer()
    )


def _tiny_whisper(seed: int = 0) -> Any:
    torch.manual_seed(seed)
    config = transformers.WhisperConfig(
        vocab_size=VOCAB_SIZE,
        num_mel_bins=80,
        d_model=16,
        encoder_layers=1,
        decoder_layers=1,
        encoder_attention_heads=2,
        decoder_attention_heads=2,
        encoder_ffn_dim=32,
        decoder_ffn_dim=32,
        max_source_positions=1500,
        max_target_positions=448,
        decoder_start_token_id=SOT,
        pad_token_id=EOT,
        bos_token_id=EOT,
        eos_token_id=EOT,
        suppress_tokens=[],
        begin_suppress_tokens=[],
    )
    model = transformers.WhisperForConditionalGeneration(config)
    generation = model.generation_config
    generation.is_multilingual = True
    generation.lang_to_id = {"<|pl|>": PL}
    generation.task_to_id = {"transcribe": TRANSCRIBE, "translate": TRANSLATE}
    generation.no_timestamps_token_id = NO_TIMESTAMPS
    generation.decoder_start_token_id = SOT
    generation.eos_token_id = EOT
    generation.pad_token_id = EOT
    return model


def _sample(row_index: int, text: str, seconds: float = 0.5) -> FleursSample:
    rng = np.random.default_rng(row_index)
    audio = (0.1 * rng.standard_normal(int(16_000 * seconds))).astype(np.float32)
    return FleursSample(
        sample_id=row_index,
        row_index=row_index,
        language=Language.POLISH,
        audio=audio,
        sample_rate=16_000,
        transcription=text,
        raw_transcription=text,
    )


def _tiny_config() -> TrainConfig:
    base = load_config(CONFIGS / "smoke_lora_pl.toml")
    return replace(
        base,
        hub_repo=REPO,
        lora=replace(base.lora, r=4, alpha=8),
        optimization=replace(
            base.optimization,
            learning_rate=1e-2,
            max_steps=4,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=1,
            fp16=False,
        ),
        evaluation=replace(base.evaluation, eval_steps=2, per_device_eval_batch_size=2),
    )


TRAIN = [_sample(i, text) for i, text in enumerate(["ala ma kota", "kot ma ale", "dom", "las"] * 2)]
VALIDATION = [_sample(100 + i, text) for i, text in enumerate(["ala ma psa", "dom i las"])]


def test_collator_builds_whisper_labels() -> None:
    processor = _processor()
    collator = WhisperCollator(processor, Language.POLISH, decoder_start_token_id=SOT)

    batch = collator([_sample(0, "ab"), _sample(1, "abcd")])

    assert processor.tokenizer.prefix == {
        "language": "polish",
        "task": "transcribe",
        "predict_timestamps": False,
    }
    assert tuple(batch["input_features"].shape) == (2, 80, 3000)
    # 0.5 s of audio = 50 of 3000 frames; the rest is padding.
    assert batch["attention_mask"].sum(dim=1).tolist() == [50, 50]
    assert tuple(batch["attention_mask"].shape) == (2, 3000)
    assert batch["labels"].tolist() == [
        [PL, TRANSCRIBE, NO_TIMESTAMPS, 10, 11, EOT, IGNORE_INDEX, IGNORE_INDEX],
        [PL, TRANSCRIBE, NO_TIMESTAMPS, 10, 11, 12, 13, EOT],
    ]


def test_collator_rejects_long_audio_and_labels() -> None:
    collator = WhisperCollator(_processor(), Language.POLISH, decoder_start_token_id=SOT)

    with pytest.raises(ValueError, match="30 s"):
        collator([_sample(0, "a", seconds=30.5)])
    with pytest.raises(ValueError, match=f"at most {MAX_LABEL_TOKENS}"):
        collator([_sample(1, "a" * MAX_LABEL_TOKENS)])


def test_lora_freezes_the_base_model_and_configures_whisper() -> None:
    config = _tiny_config()
    model = runner.apply_lora(_tiny_whisper(), config)

    trainable, total = runner.trainable_parameters(model)
    names = [name for name, p in model.named_parameters() if p.requires_grad]
    assert 0 < trainable < total
    assert names
    assert all("lora_" in name for name in names)
    assert any("encoder" in name and "fc1" in name for name in names)
    assert model.config.apply_spec_augment
    assert model.config.mask_time_prob == pytest.approx(0.05)
    assert model.generation_config.language == "polish"
    assert model.generation_config.task == "transcribe"


def test_compute_metrics_scores_like_the_evaluation_pipeline() -> None:
    compute = runner.make_compute_metrics(FakeTokenizer(), Language.POLISH)
    reference = [PL, TRANSCRIBE, NO_TIMESTAMPS, *FakeTokenizer()("ala ma kota").input_ids[4:]]
    hypothesis = [SOT, PL, TRANSCRIBE, NO_TIMESTAMPS, *FakeTokenizer()("ala ma").input_ids[4:]]
    empty = [SOT, PL, TRANSCRIBE, NO_TIMESTAMPS, EOT]
    width = len(hypothesis)
    prediction = SimpleNamespace(  # the trainer pads generated ids with -100
        predictions=np.array([hypothesis, empty + [IGNORE_INDEX] * (width - len(empty))]),
        label_ids=np.array([reference, reference]),
    )

    metrics = compute(prediction)

    # "ala ma" vs "ala ma kota": 1 deletion; empty hypothesis: 3 deletions -> 4 / 6 words.
    assert metrics["wer"] == pytest.approx(4 / 6)
    assert metrics["empty_hypotheses"] == 1.0
    assert metrics["insertion_rate"] == 0.0


def test_gradient_accumulation_matches_one_full_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The trainer evaluates when training ends; short generation keeps that fast.
    monkeypatch.setattr(runner, "GENERATION_MAX_LENGTH", 16)
    # Two samples with equal label lengths: the mean of the two per-sample means is then the
    # token mean of one batch of two. No dropout or SpecAugment, so both runs see the same
    # computation; one step from the same initial weights.
    data = [_sample(0, "ala"), _sample(1, "kot")]
    base = _tiny_config()

    def first_log(batch_size: int, accumulation: int, output: Path) -> Any:
        config = replace(
            base,
            lora=replace(base.lora, dropout=0.0),
            spec_augment=replace(base.spec_augment, mask_time_prob=0.0, mask_feature_prob=0.0),
            optimization=replace(
                base.optimization,
                max_steps=1,
                per_device_train_batch_size=batch_size,
                gradient_accumulation_steps=accumulation,
            ),
        )
        model = runner.apply_lora(_tiny_whisper(), config)
        trainer = runner.build_trainer(
            config, model, _processor(), data, data, output, None, use_cpu=True
        )
        trainer.train()
        return next(e for e in trainer.state.log_history if "loss" in e)

    full = first_log(2, 1, tmp_path / "full")
    accumulated = first_log(1, 2, tmp_path / "accumulated")

    # Without Whisper's accepts_loss_kwargs = False, both would be twice as large.
    assert accumulated["loss"] == pytest.approx(full["loss"], rel=1e-4)
    assert accumulated["grad_norm"] == pytest.approx(full["grad_norm"], rel=1e-4)


def _eval_steps(trainer: Any) -> list[int]:
    return [e["step"] for e in trainer.state.log_history if "eval_wer" in e]


def _patience_after(trainer: Any) -> int:
    stopping = next(
        cb
        for cb in trainer.callback_handler.callbacks
        if type(cb).__name__ == "EarlyStoppingCallback"
    )
    return int(stopping.early_stopping_patience_counter)


def _losses(trainer: Any) -> dict[int, float]:
    return {e["step"]: e["loss"] for e in trainer.state.log_history if "loss" in e}


def test_training_resumes_from_the_hub_exactly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A random model never emits end-of-text; short generation keeps evaluation fast.
    monkeypatch.setattr(runner, "GENERATION_MAX_LENGTH", 16)
    # CI has no GPU; a fixed reading checks that the value is recorded, not only printed.
    monkeypatch.setattr(runner, "peak_gpu_memory_gb", lambda: 1.5)
    config = _tiny_config()
    processor = _processor()

    def make_trainer(
        output: Path, hub: FakeHub | None, stop: int | None = None, *, fresh: bool = True
    ) -> Any:
        model = runner.apply_lora(_tiny_whisper(), config)
        return runner.build_trainer(
            config,
            model,
            processor,
            TRAIN,
            VALIDATION,
            output,
            hub,
            stop,
            use_cpu=True,
            evaluate_at_start=fresh,
        )

    # Reference: four uninterrupted steps.
    reference = make_trainer(tmp_path / "reference", None)
    reference.train()
    expected = _losses(reference)
    assert sorted(expected) == [1, 2, 3, 4]

    # Interrupted after step 2; the checkpoint goes to the (fake) Hub.
    remote = tmp_path / "remote"
    remote.mkdir()
    hub = FakeHub(remote)
    first = make_trainer(tmp_path / "session-1", hub, stop=2)
    first.train()
    assert first.state.global_step == 2
    assert (remote / "checkpoints" / "checkpoint-2" / "optimizer.pt").is_file()
    assert (remote / "checkpoints" / "checkpoint-2" / "rng_state.pth").is_file()

    # A new session with an empty disk resumes from the Hub.
    resume = download_for_resume(hub, REPO, tmp_path / "session-2")
    assert resume is not None
    second = make_trainer(tmp_path / "session-2", hub, fresh=False)
    second.train(resume_from_checkpoint=str(resume))

    resumed = _losses(second)
    for step in (3, 4):
        assert resumed[step] == pytest.approx(expected[step], rel=1e-5), step
    assert second.state.best_model_checkpoint is not None
    assert second.state.best_metric == pytest.approx(reference.state.best_metric)
    # Step 0 is evaluated once (fresh start), not again when resuming at step 2.
    assert _eval_steps(reference) == [0, 2, 4]
    assert _eval_steps(second) == [0, 2, 4]
    assert _patience_after(second) == _patience_after(reference)

    adapter = runner.finish_run(second, config, tmp_path / "session-2", {"device": "cpu"}, hub)
    info = json.loads((adapter / runner.RUN_INFO_FILE).read_text(encoding="utf-8"))
    assert info["global_step"] == 4
    # Every train and eval entry, including those restored from session 1's checkpoint.
    assert info["log_history"]
    assert all(e[runner.GPU_PEAK_MEMORY_KEY] == 1.5 for e in info["log_history"])
    assert info["config"]["name"] == config.name
    assert (remote / "adapter" / runner.RUN_INFO_FILE).is_file()
    assert info["best_checkpoint"] == Path(second.state.best_model_checkpoint).name
    # Whether the tiny model beats step 0 is not the point here (see the next test).
    assert (adapter / "adapter_config.json").is_file() is info["adapter_saved"]


@pytest.mark.parametrize(
    ("scores", "improved"),
    [
        ([0.1, 0.5, 0.4], False),  # every checkpoint worse than the base model
        ([0.3, 0.5, 0.3], False),  # a tie is no improvement
        ([0.5, 0.2, 0.3], True),
    ],
)
def test_adapter_is_saved_only_if_it_beats_step_0(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scores: list[float], improved: bool
) -> None:
    monkeypatch.setattr(runner, "GENERATION_MAX_LENGTH", 16)
    # Validation WER at steps 0, 2 and 4, in that order.
    remaining = iter(scores)

    def fake_metrics(tokenizer: Any, language: Language) -> Any:
        def compute(prediction: Any) -> dict[str, float]:
            wer = next(remaining)
            return {"wer": wer, "cer": 0.0, "insertion_rate": 0.0, "empty_hypotheses": 0.0}

        return compute

    monkeypatch.setattr(runner, "make_compute_metrics", fake_metrics)
    config = _tiny_config()
    remote = tmp_path / "remote"
    remote.mkdir()
    hub = FakeHub(remote)
    model = runner.apply_lora(_tiny_whisper(), config)
    trainer = runner.build_trainer(
        config,
        model,
        _processor(),
        TRAIN,
        VALIDATION,
        tmp_path / "run",
        hub,
        use_cpu=True,
        evaluate_at_start=True,
    )
    trainer.train()
    assert _eval_steps(trainer) == [0, 2, 4]
    # The trainer ignores step 0 when it picks the best checkpoint (there is no checkpoint-0).
    best_step = 2 if scores[1] <= scores[2] else 4
    assert Path(trainer.state.best_model_checkpoint).name == f"checkpoint-{best_step}"

    adapter = runner.finish_run(trainer, config, tmp_path / "run", {"device": "cpu"}, hub)

    info = json.loads((adapter / runner.RUN_INFO_FILE).read_text(encoding="utf-8"))
    assert info["step0_wer"] == pytest.approx(scores[0])
    assert info["best_metric_wer"] == pytest.approx(min(scores[1:]))
    assert info["best_checkpoint"] == f"checkpoint-{best_step}"
    assert info["outcome"] == (runner.IMPROVED if improved else runner.NOT_IMPROVED)
    assert info["improved_on_step_0"] is improved
    assert info["adapter_saved"] is improved
    # A checkpoint worse than the base model is not published as the "best" adapter.
    for folder in (adapter, remote / "adapter"):
        assert (folder / "adapter_config.json").is_file() is improved
        assert (folder / runner.RUN_INFO_FILE).is_file()
    assert hub.commits[-1] == f"{config.name}: {runner.describe_outcome(adapter / 'run_info.json')}"


def test_no_adapter_is_saved_without_a_step_0_evaluation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Regression: a missing step-0 WER used to count as an improvement.
    monkeypatch.setattr(runner, "GENERATION_MAX_LENGTH", 16)
    remaining = iter([0.2, 0.1])  # steps 2 and 4: training "improves", but on what?

    def fake_metrics(tokenizer: Any, language: Language) -> Any:
        def compute(prediction: Any) -> dict[str, float]:
            wer = next(remaining)
            return {"wer": wer, "cer": 0.0, "insertion_rate": 0.0, "empty_hypotheses": 0.0}

        return compute

    monkeypatch.setattr(runner, "make_compute_metrics", fake_metrics)
    config = _tiny_config()
    remote = tmp_path / "remote"
    remote.mkdir()
    hub = FakeHub(remote)
    model = runner.apply_lora(_tiny_whisper(), config)
    trainer = runner.build_trainer(
        config,
        model,
        _processor(),
        TRAIN,
        VALIDATION,
        tmp_path / "run",
        hub,
        use_cpu=True,
        evaluate_at_start=False,
    )
    trainer.train()
    assert _eval_steps(trainer) == [2, 4]
    assert Path(trainer.state.best_model_checkpoint).name == "checkpoint-4"

    adapter = runner.finish_run(trainer, config, tmp_path / "run", {"device": "cpu"}, hub)

    info = json.loads((adapter / runner.RUN_INFO_FILE).read_text(encoding="utf-8"))
    assert info["outcome"] == runner.NOT_COMPARED
    assert info["step0_wer"] is None
    assert info["improved_on_step_0"] is None
    assert info["adapter_saved"] is False
    assert info["best_checkpoint"] == "checkpoint-4"
    for folder in (adapter, remote / "adapter"):
        assert not (folder / "adapter_config.json").exists()
        assert (folder / runner.RUN_INFO_FILE).is_file()
    assert "Not compared with step 0" in hub.commits[-1]
