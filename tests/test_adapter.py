"""Loading a trained adapter for evaluation, with a tiny random Whisper (runs in CI)."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import huggingface_hub
import pytest

from polyglotspeech.asr import whisper
from polyglotspeech.asr.whisper import BASELINE_MODEL, ModelSpec, download_adapter

ADAPTER = ModelSpec("owner/adapter", "a" * 40)


@pytest.fixture
def adapter_repo(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[dict[str, Any]]:
    """Serves ``tmp_path`` as the adapter repository and records the requests."""
    calls: list[dict[str, Any]] = []

    def fake_download(repo_id: str, **kwargs: Any) -> str:
        calls.append({"repo_id": repo_id, **kwargs})
        return str(tmp_path)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_download)
    return calls


def test_download_is_pinned_and_limited_to_safetensors(
    adapter_repo: list[dict[str, Any]], tmp_path: Path
) -> None:
    (tmp_path / "adapter").mkdir()
    (tmp_path / "adapter" / "adapter_config.json").write_text("{}", encoding="utf-8")
    # A run without an improvement publishes no weights.
    with pytest.raises(FileNotFoundError, match=r"no adapter/adapter_model\.safetensors"):
        download_adapter(ADAPTER)

    (tmp_path / "adapter" / "adapter_model.safetensors").write_bytes(b"")
    (tmp_path / "adapter" / "run_info.json").write_text("{}", encoding="utf-8")
    assert download_adapter(ADAPTER) == tmp_path / "adapter"
    assert adapter_repo[-1] == {
        "repo_id": "owner/adapter",
        "revision": "a" * 40,
        "allow_patterns": [
            "adapter/adapter_config.json",
            "adapter/adapter_model.safetensors",
            "adapter/run_info.json",
        ],
    }


def _tiny_whisper(transformers: Any, torch: Any) -> Any:
    torch.manual_seed(0)
    config = transformers.WhisperConfig(
        vocab_size=64,
        d_model=16,
        encoder_layers=1,
        decoder_layers=1,
        encoder_attention_heads=2,
        decoder_attention_heads=2,
        encoder_ffn_dim=32,
        decoder_ffn_dim=32,
        max_source_positions=50,
        max_target_positions=32,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=1,
        decoder_start_token_id=2,
        suppress_tokens=None,
        begin_suppress_tokens=None,
    )
    model = transformers.WhisperForConditionalGeneration(config).eval()
    model.name_or_path = BASELINE_MODEL.repo_id
    return model


def test_the_merged_model_computes_what_the_adapter_was_trained_to(
    adapter_repo: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    peft = pytest.importorskip("peft")
    features, tokens = torch.randn(1, 80, 100), torch.tensor([[2, 5, 9]])

    def logits(model: Any) -> Any:
        with torch.no_grad():
            return model(input_features=features, decoder_input_ids=tokens).logits

    trained = peft.get_peft_model(
        _tiny_whisper(transformers, torch),
        peft.LoraConfig(r=2, lora_alpha=4, target_modules=["q_proj", "v_proj"]),
    ).eval()
    for name, parameter in trained.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(parameter)  # zero until trained
    # PEFT would otherwise fetch the real whisper-small config to compare vocabulary sizes.
    trained.save_pretrained(str(tmp_path / "adapter"), save_embedding_layers=False)
    record = {"config": {"base_model": asdict(BASELINE_MODEL)}}
    (tmp_path / "adapter" / "run_info.json").write_text(json.dumps(record), encoding="utf-8")

    base = _tiny_whisper(transformers, torch)
    before = logits(base)
    requested: dict[str, Any] = {}

    def fake_model(repo_id: str, **kwargs: Any) -> Any:
        requested.update(kwargs)
        return base

    monkeypatch.setattr(
        transformers.WhisperForConditionalGeneration, "from_pretrained", staticmethod(fake_model)
    )
    monkeypatch.setattr(
        transformers.WhisperProcessor, "from_pretrained", staticmethod(lambda *a, **k: None)
    )

    transcriber = whisper.WhisperTranscriber.from_pretrained(
        BASELINE_MODEL, device="cpu", adapter=ADAPTER
    )

    merged = transcriber._model
    assert type(merged).__name__ == "WhisperForConditionalGeneration"  # no PEFT wrapper left
    assert requested["dtype"] is torch.float32
    assert torch.allclose(logits(merged), logits(trained), atol=1e-5)
    assert not torch.allclose(logits(merged), before, atol=1e-3)
    other_revision = ModelSpec(BASELINE_MODEL.repo_id, "b" * 40)
    with pytest.raises(ValueError, match="trained on openai/whisper-small@973afd24965f, not on"):
        whisper.merge_adapter(base, other_revision, tmp_path / "adapter")
