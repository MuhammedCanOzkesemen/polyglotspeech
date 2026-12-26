"""LoRA for Cohere Transcribe 2: which parts learn, and what a training step gets.

Needs the optional ``train`` extra. The convolutions, the embeddings and the word timestamp heads
stay as they are.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from polyglotspeech.asr.cohere import TRANSCRIPT_MODE
from polyglotspeech.asr.whisper import WHISPER_SAMPLE_RATE, ModelSpec
from polyglotspeech.languages import Language

NANO = ModelSpec(
    "CohereLabs/cohere-transcribe-2.0-nano", "d99838e261282b5198596c33d7a106ca66230ff0"
)
_LAYERS = r".*\b({})\.layers\..*\.(q|k|v|o|gate|up|down)_proj"
# Linear layers of attention and feed-forward.
LORA_TARGETS = {
    "decoder": _LAYERS.format("decoder"),
    "encoder and decoder": _LAYERS.format("encoder|decoder"),
}
MAX_SECONDS = 30.0  # the processor cuts longer audio, which labels do not allow
END = "<|endoftext|>"


def add_adapter(model: Any, targets: str, rank: int = 16) -> Any:
    """LoRA on a frozen model. The running statistics of BatchNorm are frozen as well."""
    from peft import LoraConfig, get_peft_model

    adapted = get_peft_model(
        model, LoraConfig(r=rank, lora_alpha=rank, lora_dropout=0.0, target_modules=targets)
    )
    adapted.train()
    freeze_statistics(adapted)
    return adapted


def freeze_statistics(model: Any) -> None:
    """They are no weights, so an adapter file would not contain a change of them.

    Call it again after every ``model.train()``.
    """
    import torch

    for module in model.modules():
        if isinstance(module, torch.nn.BatchNorm1d):
            module.eval()


def training_inputs(
    processor: Any,
    audios: Sequence[npt.NDArray[np.float32]],
    texts: Sequence[str],
    language: Language,
) -> Any:
    """The prompt of use, followed by the text. Only the text and its end are labels.

    Raises:
        ValueError: If a recording is too long or has no text.
    """
    if len(audios) != len(texts):
        raise ValueError(f"{len(audios)} recordings, but {len(texts)} texts")
    if any(audio.size > MAX_SECONDS * WHISPER_SAMPLE_RATE for audio in audios):
        raise ValueError(f"A recording is longer than {MAX_SECONDS:.0f} s")
    if not all(text.strip() for text in texts):
        raise ValueError("A recording has no text")
    prompts = processor.apply_transcription_request(
        list(audios), language=language.value, transcript_mode=TRANSCRIPT_MODE, tokenize=False
    )
    complete = [f"{prompt}{text.strip()}{END}" for prompt, text in zip(prompts, texts, strict=True)]
    return processor(audio=list(audios), text=complete, output_labels=True)
