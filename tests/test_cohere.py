from __future__ import annotations

import re
from typing import Any

import numpy as np
import pytest

from polyglotspeech.asr.cohere import COHERE_MODELS, CohereTranscriber
from polyglotspeech.asr.whisper import DecodingConfig, ModelSpec
from polyglotspeech.languages import Language

_SPEC = ModelSpec("example/cohere", "a" * 40)
_SPECIAL = ["<pad>", "<unk>", "<|endoftext|>", "<|startoftranscript|>", "<|startofcontext|>"]
_SPECIAL += ["<|pnc|>", "<|verbatim|>", "<|pl|>", "<|en|>"]
_WORDS = ["\u2581", "ala", "ma", "kota", "psa", "dom"]
# The prompt of the published model's template, without its checks.
_TEMPLATE = (
    "<|startofcontext|><|startoftranscript|><|pnc|>"
    "{%- for content in messages[0]['content'] if content['type'] == 'text' -%}"
    "{{- '<|' ~ content['transcript_mode'] ~ '|><|' ~ content['language'] ~ '|>' -}}"
    "{%- endfor -%}"
)


def _noise(seconds: float) -> np.ndarray[Any, np.dtype[np.float32]]:
    rng = np.random.default_rng(round(seconds * 100))
    return (0.1 * rng.standard_normal(round(seconds * 16_000))).astype(np.float32)


def test_every_model_is_pinned_to_a_full_commit_hash() -> None:
    assert COHERE_MODELS
    for spec in COHERE_MODELS.values():
        assert re.fullmatch(r"[0-9a-f]{40}", spec.revision)


def test_turkish_is_refused_before_inference() -> None:
    transcriber = CohereTranscriber(None, None, _SPEC, "cpu")
    with pytest.raises(ValueError, match="does not support Turkish"):
        transcriber.transcribe([_noise(1)], Language.TURKISH)


def test_audio_is_validated_and_no_audio_returns_nothing() -> None:
    transcriber = CohereTranscriber(None, None, _SPEC, "cpu")
    with pytest.raises(ValueError, match="NaN or infinite"):
        transcriber.transcribe([np.array([np.nan], dtype=np.float32)], Language.POLISH)
    assert transcriber.transcribe([], Language.POLISH) == []


@pytest.fixture(scope="module")
def tiny() -> tuple[Any, Any]:
    """The real transformers classes with a random two-layer model and a small vocabulary."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers

    def tokenizer(special: list[str], words: list[str]) -> Any:
        vocabulary = {token: i for i, token in enumerate([*special, *words])}
        backend = Tokenizer(models.WordLevel(vocabulary, unk_token=special[0]))
        backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        # Like the published tokenizer: the word-start marker becomes a space.
        backend.decoder = decoders.Replace("\u2581", " ")
        return transformers.PreTrainedTokenizerFast(
            tokenizer_object=backend,
            unk_token=special[0],
            pad_token=special[0],
            eos_token="<|endoftext|>" if "<|endoftext|>" in special else None,
            additional_special_tokens=special[1:],
        )

    ids = {token: i for i, token in enumerate([*_SPECIAL, *_WORDS])}
    processor = transformers.CohereAsrV2Processor(
        transformers.CohereAsrFeatureExtractor(feature_size=8),
        tokenizer(_SPECIAL, _WORDS),
        tokenizer(["<unk>"], _WORDS),
        chat_template=_TEMPLATE,
        subsampling_factor=4,
    )
    tokens = {
        "pad_token_id": ids["<pad>"],
        "bos_token_id": ids["<|startoftranscript|>"],
        "eos_token_id": ids["<|endoftext|>"],
    }
    small = {"hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 2}
    config = transformers.CohereAsrV2Config(
        encoder_config={
            **small,
            "num_attention_heads": 2,
            "subsampling_factor": 4,
            "subsampling_conv_channels": 8,
            "num_mel_bins": 8,
        },
        decoder_config={
            **small,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "max_position_embeddings": 512,
            "vocab_size": len(ids),
            **tokens,
        },
        alignment_head_config={
            "word_timestamp_layer": 0,
            "word_boundary_layer": 1,
            "vocab_size": 7,
            "hidden_size": 8,
            "word_boundary_dilations": (1, 2),
        },
        vocab_size=len(ids),
        decoder_start_token_id=ids["\u2581"],
        **tokens,
    )
    torch.manual_seed(0)
    return transformers.CohereAsrV2ForConditionalGeneration(config).eval(), processor


def _record_calls(monkeypatch: pytest.MonkeyPatch, model: Any) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    generate = model.generate

    def recorded(**kwargs: Any) -> Any:
        calls.append(kwargs)
        return generate(**kwargs)

    monkeypatch.setattr(model, "generate", recorded)
    return calls


@pytest.mark.parametrize("language", [Language.POLISH, Language.ENGLISH])
def test_the_prompt_names_the_language_and_decoding_is_greedy(
    tiny: tuple[Any, Any], monkeypatch: pytest.MonkeyPatch, language: Language
) -> None:
    model, processor = tiny
    calls = _record_calls(monkeypatch, model)
    decoding = DecodingConfig(max_new_tokens=5)

    texts = CohereTranscriber(model, processor, _SPEC, "cpu", decoding).transcribe(
        [_noise(1), _noise(2.5)], language
    )

    assert len(texts) == 2
    assert not any("<|" in text for text in texts)  # the prompt is not part of the text
    (call,) = calls
    for prompt in call["decoder_input_ids"]:
        assert processor.tokenizer.convert_ids_to_tokens(prompt.tolist()) == [
            "\u2581",
            "<|startofcontext|>",
            "<|startoftranscript|>",
            "<|pnc|>",
            "<|verbatim|>",
            f"<|{language.value}|>",
        ]
    # The mask covers each utterance's own frames, not the padding.
    assert call["attention_mask"].sum(dim=-1).tolist() == [100, 250]
    assert (call["num_beams"], call["do_sample"], call["max_new_tokens"]) == (1, False, 5)


def test_long_audio_is_cut_and_joined_to_one_text_per_utterance(
    tiny: tuple[Any, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    model, processor = tiny
    rows = ["ala", "ma", "kota", "psa"]

    def fixed_words(**kwargs: Any) -> Any:
        prompts = kwargs["decoder_input_ids"]
        words = processor.tokenizer.convert_tokens_to_ids(rows[: len(prompts)])
        return torch.cat([prompts, torch.tensor(words)[:, None]], dim=1)

    monkeypatch.setattr(model, "generate", fixed_words)

    texts = CohereTranscriber(model, processor, _SPEC, "cpu").transcribe(
        [_noise(1), _noise(40), _noise(2)], Language.POLISH
    )

    assert texts == ["ala", "ma kota", "psa"]


def test_the_run_records_the_real_precision(tiny: tuple[Any, Any]) -> None:
    model, processor = tiny
    transcriber = CohereTranscriber(model, processor, _SPEC, "cpu")
    assert transcriber.precision == "fp32"
    assert transcriber.model == _SPEC
    assert transcriber.device == "cpu"
    # Two model families may differ in how they handle long audio, so it is recorded.
    assert transcriber.decoding.long_form != DecodingConfig().long_form


def test_from_pretrained_pins_revision_and_disables_remote_code_and_kernels(
    tiny: tuple[Any, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    calls: list[dict[str, Any]] = []

    def loader(result: Any) -> Any:
        def load(repo_id: str, **kwargs: Any) -> Any:
            calls.append({"repo_id": repo_id, **kwargs})
            return result

        return staticmethod(load)

    model, processor = tiny
    monkeypatch.setattr(transformers.CohereAsrV2Processor, "from_pretrained", loader(processor))
    monkeypatch.setattr(
        transformers.CohereAsrV2ForConditionalGeneration, "from_pretrained", loader(model)
    )

    CohereTranscriber.from_pretrained(_SPEC, device="cpu")

    pinned = {"repo_id": "example/cohere", "revision": "a" * 40, "trust_remote_code": False}
    assert calls == [
        pinned,
        {**pinned, "dtype": torch.float32, "use_safetensors": True, "use_kernels": False},
    ]


def test_recognize_returns_the_same_text_with_a_confidence(tiny: tuple[Any, Any]) -> None:
    model, processor = tiny
    decoding = DecodingConfig(max_new_tokens=5)
    transcriber = CohereTranscriber(model, processor, _SPEC, "cpu", decoding)
    audios = [_noise(1), _noise(2.5)]

    hypotheses = transcriber.recognize(audios, Language.POLISH)

    assert [h.text for h in hypotheses] == transcriber.transcribe(audios, Language.POLISH)
    assert all(h.confidence is not None and 0 < h.confidence <= 1 for h in hypotheses)
