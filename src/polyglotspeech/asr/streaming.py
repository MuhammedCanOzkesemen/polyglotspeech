"""Live speech recognition: text that grows while somebody speaks.

Nemotron 3.5 ASR Streaming reads the sound in blocks and remembers what it needs of the earlier
ones, so nothing is calculated twice. It never changes a word that it has written. A longer delay
lets it hear more of what follows, and it makes fewer mistakes.

The search is written out here instead of calling ``generate``: a page has to take sound when it
arrives, and the measurement needs the time of every stage. Tests compare both.

Requires the optional ``asr`` extra.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from polyglotspeech.asr.whisper import ModelSpec, validate_audio
from polyglotspeech.languages import Language

# Licence: OpenMDW 1.1. Pass it on together with the weights.
NEMOTRON = ModelSpec(
    "nvidia/nemotron-3.5-asr-streaming-0.6b", "ea30d66debe3740a08b573244286791d423d6b3e"
)
# Milliseconds of sound in a block, and how many later frames of 80 ms the network waits for.
DELAYS = {320: 3, 560: 6, 1120: 13}
SAMPLE_RATE = 16_000
STAGES = ("features", "network", "search")
# Silence after the last word, because the model writes a word a little after it was spoken.
_TAIL_SECONDS = 0.4


@dataclass(frozen=True, slots=True)
class Block:
    """What one block of sound cost, and what it changed."""

    heard_seconds: float  # sound that had to arrive before the block could start
    stage_seconds: dict[str, float]
    new_tokens: int


class StreamingRecognizer:
    """A loaded model. :meth:`start` begins one utterance."""

    def __init__(self, model: Any, processor: Any, delay_ms: int = 560) -> None:
        self.model = model
        self.processor = processor
        self.lookahead = DELAYS[delay_ms]

    @classmethod
    def from_pretrained(
        cls, spec: ModelSpec = NEMOTRON, delay_ms: int = 560, device: str = "cpu"
    ) -> StreamingRecognizer:  # pragma: no cover (downloads)
        """Load the pinned model. Never runs remote code."""
        import torch
        from transformers import AutoModelForRNNT, AutoProcessor

        load_processor: Any = AutoProcessor.from_pretrained
        processor = load_processor(spec.repo_id, revision=spec.revision)
        model = AutoModelForRNNT.from_pretrained(
            spec.repo_id,
            revision=spec.revision,
            dtype=torch.float32 if device == "cpu" else torch.float16,
        )
        return cls(model.to(device).eval(), processor, delay_ms)

    def start(self, language: Language) -> StreamingSession:
        return StreamingSession(self, language)


class StreamingSession:
    """One utterance. Give it sound of any length with :meth:`feed`, then call :meth:`finish`."""

    def __init__(self, recognizer: StreamingRecognizer, language: Language) -> None:
        import torch

        self._torch = torch
        self._model = recognizer.model
        self._extractor = recognizer.processor.feature_extractor
        self._tokenizer = recognizer.processor.tokenizer
        self._lookahead = recognizer.lookahead
        self._prompt = torch.tensor([recognizer.processor.prompt_dictionary[language.value]])
        self._audio = np.zeros(0, dtype=np.float32)
        self._offset = 0  # samples that are no longer kept
        self._frames = 0  # of 10 ms, that the network has read
        self._caches: dict[str, Any] = {}
        self._state: Any = None
        self._written: Any = None  # what the text so far looks like to the network
        self.tokens: list[int] = []
        self.blocks: list[Block] = []

    @property
    def text(self) -> str:
        return str(self._tokenizer.decode(self.tokens, skip_special_tokens=True)).strip()

    def feed(self, audio: npt.NDArray[np.float32]) -> str:
        """Add sound at 16 kHz and return the whole text so far."""
        if audio.size:
            validate_audio(audio)
            self._audio = np.concatenate([self._audio, audio])
        while (block := self._next_block()) is not None:
            self._read(*block)
        return self.text

    def finish(self) -> str:
        """The rest of the sound, filled up with silence to a whole block."""
        silence = round(_TAIL_SECONDS * SAMPLE_RATE)
        end = self._offset + self._audio.size + silence
        while self._bounds()[1] < end:
            self.feed(np.zeros(self._bounds()[1] - self._offset - self._audio.size, np.float32))
        return self.feed(
            np.zeros(max(0, self._bounds()[1] - self._offset - self._audio.size), np.float32)
        )

    def _bounds(self) -> tuple[int, int, int]:
        """First and last sample of the next block, and its number of frames."""
        hop, window = self._extractor.hop_length, self._extractor.win_length
        factor = self._model.config.encoder_config.subsampling_factor
        if self._frames == 0:
            frames = 1 + factor * self._lookahead
            return 0, (frames - 1) * hop + window // 2, frames
        frames = factor * (self._lookahead + 1)
        start = self._frames * hop - self._extractor.n_fft // 2
        return start, start + frames * hop + window, frames

    def _next_block(self) -> tuple[npt.NDArray[np.float32], int, float] | None:
        start, end, frames = self._bounds()
        if self._offset + self._audio.size < end:
            return None
        self._audio = self._audio[start - self._offset :]
        self._offset = start
        return self._audio[: end - start], frames, end / SAMPLE_RATE

    def _read(self, audio: npt.NDArray[np.float32], frames: int, heard: float) -> None:
        torch, before, seconds = self._torch, len(self.tokens), {}
        with torch.inference_mode():
            begin = time.perf_counter()
            features = self._extractor(
                audio, sampling_rate=SAMPLE_RATE, center=self._frames == 0, return_tensors="pt"
            ).input_features[:, :frames]
            seconds["features"] = time.perf_counter() - begin

            begin = time.perf_counter()
            output = self._model.get_audio_features(
                input_features=features.to(self._model.device, self._model.dtype),
                num_lookahead_tokens=self._lookahead,
                use_cache=True,
                output_attention_mask=False,
                prompt_ids=self._prompt,
                **self._caches,
            )
            self._caches = {"cache": output.cache, "padding_cache": output.padding_cache}
            if self._model.device.type == "cuda":  # pragma: no cover (no GPU in CI)
                torch.cuda.synchronize()  # otherwise the search would get the time of the network
            seconds["network"] = time.perf_counter() - begin

            begin = time.perf_counter()
            for sound in output.pooler_output[0]:
                self._search(sound)
            seconds["search"] = time.perf_counter() - begin
        self._frames += frames
        self.blocks.append(Block(heard, seconds, len(self.tokens) - before))

    def _search(self, sound: Any) -> None:
        """The most probable words for 80 ms of sound: usually none, sometimes several."""
        config = self._model.config
        if self._written is None:
            self._remember(config.blank_token_id)
        for _ in range(config.max_symbols_per_step):
            token = int(self._model.joint(self._written, sound).argmax())
            if token == config.blank_token_id:
                return
            self.tokens.append(token)
            self._remember(token)

    def _remember(self, token: int) -> None:
        decoder = self._model.decoder
        embedded = decoder.embedding(self._torch.tensor([[token]], device=self._model.device))
        output, self._state = decoder.lstm(embedded, self._state)
        self._written = decoder.decoder_projector(output)[0, 0]
