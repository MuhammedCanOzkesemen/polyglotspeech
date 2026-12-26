"""The architecture of Cohere Transcribe 2 takes a LoRA adapter. Tiny random models, no download."""

from __future__ import annotations

from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("peft")


@pytest.fixture
def study(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    module = pytest.importorskip("finetuning_feasibility")
    assert isinstance(module, ModuleType)
    return module


def _tiny_model() -> Any:
    torch.manual_seed(0)
    config = transformers.CohereAsrV2Config(
        encoder_config={
            "hidden_size": 16,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "intermediate_size": 32,
            "subsampling_conv_channels": 4,
        },
        decoder_config={
            "vocab_size": 64,
            "hidden_size": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "intermediate_size": 32,
            "encoder_hidden_size": 16,
        },
        alignment_head_config={
            "vocab_size": 32,
            "hidden_size": 8,
            "word_timestamp_layer": 0,
            "word_boundary_layer": 1,
        },
        vocab_size=64,
    )
    return transformers.CohereAsrV2ForConditionalGeneration(config)


@pytest.mark.parametrize("part", ["decoder", "encoder and decoder"])
def test_only_the_adapter_learns(study: ModuleType, part: str) -> None:
    model = study.add_adapter(_tiny_model(), study.PARTS[part], rank=2)
    learning = [name for name, value in model.named_parameters() if value.requires_grad]
    assert learning
    assert all("lora_" in name and "alignment_head" not in name for name in learning)
    assert any(".encoder.layers" in name for name in learning) == (part != "decoder")
    for layer in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
        assert any(layer in name for name in learning), layer

    statistics = {n: b.clone() for n, b in model.named_buffers() if "running" in n}
    assert statistics
    loss = model(**study.batch(model.config, 2, 1.0, 6, torch.float32)).loss
    assert torch.isfinite(loss)
    loss.backward()
    for name, value in model.named_parameters():
        assert (value.grad is not None) == value.requires_grad, name
        if "lora_B" in name:
            assert value.grad.abs().sum() > 0, name
    after = dict(model.named_buffers())
    assert all(torch.equal(value, after[name]) for name, value in statistics.items())


def test_a_merged_adapter_gives_the_same_result(study: ModuleType) -> None:
    model = study.add_adapter(_tiny_model(), study.PARTS["encoder and decoder"], rank=2)
    with torch.no_grad():
        for name, value in model.named_parameters():
            if "lora_B" in name:
                value.normal_(std=0.1)
    model.eval()
    inputs = study.batch(model.config, 1, 1.0, 6, torch.float32)
    with torch.no_grad():
        adapted = model(**inputs).logits
        with model.disable_adapter():
            assert not torch.allclose(model(**inputs).logits, adapted, atol=1e-4)
        merged = model.merge_and_unload()(**inputs).logits
    assert torch.allclose(merged, adapted, atol=1e-4)


def test_the_selection_drops_inventions_and_repeats(study: ModuleType) -> None:
    def said(text: str, video: str, seconds: float = 1.0) -> dict[str, Any]:
        return {"words": text, "duration": seconds, "original_audio_id": video}

    rows = [said("dzięki za oglądanie", "a"), said("mam 3 koty", "a"), said("", "a")]
    rows += [said("tak", "a", seconds=9.0)]  # too slow: probably not all of the speech
    assert study.useful(rows) == []
    one_video = [said(f"słowo {letter}", "a") for letter in "abcdef"]
    assert len(study.useful(one_video, per_video=4)) == 4
    assert len(study.useful([said("dobrze", str(n)) for n in range(9)])) == 5
