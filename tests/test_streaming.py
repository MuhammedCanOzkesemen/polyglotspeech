from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from polyglotspeech.asr.streaming import DELAYS, SAMPLE_RATE, StreamingRecognizer
from polyglotspeech.languages import Language

BLANK = 19


def _noise(seconds: float) -> npt.NDArray[np.float32]:
    rng = np.random.default_rng(7)
    return (0.1 * rng.standard_normal(round(seconds * SAMPLE_RATE))).astype(np.float32)


@pytest.fixture(scope="module")
def model() -> Any:
    """The real network of transformers with two small layers and random weights."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(1)
    config = transformers.Nemotron3_5AsrConfig(
        encoder_config={
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "num_mel_bins": 128,
            "subsampling_conv_channels": 4,
            "supported_num_lookahead_tokens": [3, 0, 6, 13],
            "default_num_lookahead_tokens": 3,
        },
        vocab_size=20,
        blank_token_id=BLANK,
        pad_token_id=0,
        decoder_hidden_size=16,
        num_decoder_layers=2,
        prompt_intermediate_size=16,
        max_symbols_per_step=3,
    )
    return transformers.Nemotron3_5AsrForRNNT(config).eval()


@pytest.fixture(scope="module")
def processor() -> Any:
    transformers = pytest.importorskip("transformers")
    extractor = transformers.NemotronAsrStreamingFeatureExtractor(feature_size=128, win_length=400)

    def decode(tokens: list[int], skip_special_tokens: bool) -> str:
        return " " + " ".join(map(str, tokens))

    return SimpleNamespace(
        feature_extractor=extractor,
        tokenizer=SimpleNamespace(decode=decode),
        prompt_dictionary={"pl": 17, "en": 0},
    )


# It stops at the end of the sound and not at a length.
@pytest.mark.filterwarnings("ignore:Using the model-agnostic default")
@pytest.mark.parametrize("delay", DELAYS)
def test_the_search_writes_what_transformers_writes(model: Any, processor: Any, delay: int) -> None:
    torch = pytest.importorskip("torch")
    session = StreamingRecognizer(model, processor, delay).start(Language.POLISH)
    audio = _noise(4.0)
    session.feed(audio)
    count = len(session.blocks)
    assert count >= 2

    def blocks() -> Any:
        """The documented loop of transformers, with the same whole blocks."""
        lookahead, position = DELAYS[delay], 0
        for number in range(count):
            frames = 1 + 8 * lookahead if number == 0 else 8 * (lookahead + 1)
            start = 0 if number == 0 else position * 160 - 256
            end = (frames - 1) * 160 + 200 if number == 0 else start + frames * 160 + 400
            features = processor.feature_extractor(
                audio[start:end], sampling_rate=SAMPLE_RATE, center=number == 0, return_tensors="pt"
            ).input_features
            position += frames
            yield features[:, :frames]

    with torch.inference_mode():
        output = model.generate(
            input_features=blocks(),
            num_lookahead_tokens=DELAYS[delay],
            prompt_ids=torch.tensor([17]),
            decoder_start_token_id=BLANK,
        )
    expected = [token for token in output.sequences[0].tolist() if token != BLANK]
    assert expected
    assert session.tokens == expected


def test_the_size_of_the_pieces_does_not_matter(model: Any, processor: Any) -> None:
    recognizer = StreamingRecognizer(model, processor, 320)
    audio = _noise(2.3)
    whole, pieces = recognizer.start(Language.ENGLISH), recognizer.start(Language.ENGLISH)
    whole.feed(audio)
    texts = [pieces.feed(piece) for piece in np.split(audio, [10, 700, 9_000, 9_001, 30_000])]
    assert whole.finish() == pieces.finish()
    assert texts == sorted(texts, key=len)  # words are only added
    assert len(whole.blocks) == len(pieces.blocks)


def test_the_last_words_are_not_lost(model: Any, processor: Any) -> None:
    session = StreamingRecognizer(model, processor, 1120).start(Language.POLISH)
    assert session.feed(_noise(0.3)) == ""  # not a whole block yet
    assert session.finish() != ""
    assert session.blocks[0].heard_seconds == pytest.approx(1.0525)
    assert set(session.blocks[0].stage_seconds) == {"features", "network", "search"}
    assert sum(block.new_tokens for block in session.blocks) == len(session.tokens)
    long = StreamingRecognizer(model, processor, 1120).start(Language.POLISH)
    long.feed(_noise(3.0))
    long.finish()
    assert long.blocks[-1].heard_seconds >= 3.4


def test_unusable_sound_is_refused(model: Any, processor: Any) -> None:
    session = StreamingRecognizer(model, processor).start(Language.POLISH)
    with pytest.raises(ValueError, match="NaN or infinite"):
        session.feed(np.array([np.nan], dtype=np.float32))
