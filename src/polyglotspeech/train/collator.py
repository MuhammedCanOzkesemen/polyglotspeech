"""Batch construction for Whisper fine-tuning.

Labels follow Whisper's decoder format::

    <|startoftranscript|> <|pl|> <|transcribe|> <|notimestamps|> text <|endoftext|>

The model prepends ``<|startoftranscript|>`` itself when it shifts the labels right to build
the decoder input, so that token is removed from the labels here. Padding positions are set to
-100, which the loss ignores. Nothing is truncated: audio over 30 s and labels over the
decoder's length limit are rejected.

The batch includes the feature ``attention_mask`` (1 for audio, 0 for the padding up to 30 s).
The encoder does not use it, but Whisper's SpecAugment does: without it, time masks are spread
over the padding as well, and with FLEURS's mean length of about 12 s most of them would mask
silence. ``generate`` also expects it, as in ``polyglotspeech eval``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from polyglotspeech.asr.whisper import WHISPER_SAMPLE_RATE, is_long_form
from polyglotspeech.data.fleurs import FleursSample
from polyglotspeech.languages import Language, get_spec

IGNORE_INDEX = -100
# Whisper's decoder has 448 positions; labels include the prompt and end-of-text tokens.
MAX_LABEL_TOKENS = 448


class WhisperCollator:
    """Turns :class:`FleursSample` lists into feature, attention-mask and label tensors."""

    def __init__(self, processor: Any, language: Language, decoder_start_token_id: int) -> None:
        self._feature_extractor = processor.feature_extractor
        self._tokenizer = processor.tokenizer
        self._tokenizer.set_prefix_tokens(
            language=get_spec(language).whisper_language,
            task="transcribe",
            predict_timestamps=False,
        )
        self._decoder_start_token_id = decoder_start_token_id

    def __call__(self, samples: Sequence[FleursSample]) -> dict[str, Any]:
        import torch  # optional dependency, imported on use

        for sample in samples:
            if is_long_form(sample.audio):
                raise ValueError(
                    f"Row {sample.row_index} is {sample.duration_seconds:.1f} s; training "
                    "supports single 30 s windows only"
                )
        features = self._feature_extractor(
            [sample.audio for sample in samples],
            sampling_rate=WHISPER_SAMPLE_RATE,
            return_attention_mask=True,
            return_tensors="pt",
        )

        label_ids: list[list[int]] = []
        for sample in samples:
            ids = list(self._tokenizer(sample.raw_transcription).input_ids)
            if len(ids) > MAX_LABEL_TOKENS:
                raise ValueError(
                    f"Row {sample.row_index} has {len(ids)} label tokens; at most "
                    f"{MAX_LABEL_TOKENS} fit the decoder"
                )
            if ids and ids[0] == self._decoder_start_token_id:
                ids = ids[1:]
            label_ids.append(ids)

        width = max(len(ids) for ids in label_ids)
        labels = torch.full((len(samples), width), IGNORE_INDEX, dtype=torch.long)
        for row, ids in enumerate(label_ids):
            labels[row, : len(ids)] = torch.tensor(ids, dtype=torch.long)
        return {
            "input_features": features.input_features,
            "attention_mask": features.attention_mask,
            "labels": labels,
        }
