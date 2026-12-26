"""LoRA for Cohere Transcribe 2: which parts learn, and what a training step gets.

Needs the optional ``train`` extra. The convolutions, the embeddings and the word timestamp heads
stay as they are.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from polyglotspeech.asr.cohere import TRANSCRIPT_MODE, CohereTranscriber
from polyglotspeech.asr.whisper import WHISPER_SAMPLE_RATE, ModelSpec, resolve_dtype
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


def load_original(device: str) -> tuple[Any, Any]:
    """Nano with 32-bit weights, as training and merging need it, and its processor."""
    import torch
    from transformers import CohereAsrV2ForConditionalGeneration, CohereAsrV2Processor

    source: dict[str, Any] = {"revision": NANO.revision, "trust_remote_code": False}
    processor = CohereAsrV2Processor.from_pretrained(NANO.repo_id, **source)
    model = CohereAsrV2ForConditionalGeneration.from_pretrained(
        NANO.repo_id, dtype=torch.float32, use_safetensors=True, use_kernels=False, **source
    )
    return model.to(device), processor


def require_ordinary_weights(model: Any) -> None:
    """Every weight has 32 bits, and every adapted layer is the usual one of PEFT.

    PEFT warns that the torchao of Kaggle is too old, and then does without it. That concerns
    quantised weights only. Here are none, and this check proves it.

    Raises:
        TypeError: If a weight or a layer is of another kind.
    """
    import torch
    from peft.tuners.lora import Linear, LoraLayer

    layers = {type(m) for m in model.modules() if isinstance(m, LoraLayer)}
    weights = {(type(p), p.dtype) for p in model.parameters()}
    if layers != {Linear} or weights != {(torch.nn.Parameter, torch.float32)}:
        raise TypeError(f"Unexpected layers or weights: {layers}, {weights}")


def scaled_configuration(adapter: Path, strength: float) -> Any:
    """The configuration of an adapter whose effect is multiplied by ``strength``."""
    from peft import PeftConfig

    configuration: Any = PeftConfig.from_pretrained(str(adapter))
    configuration.lora_alpha *= strength
    return configuration


def load_trained(adapter: Path, device: str, strength: float = 1.0) -> CohereTranscriber:
    """Nano with a merged adapter, in the precision of use. Afterwards it is an ordinary model."""
    from peft import PeftModel

    model, processor = load_original(device)
    adapted = PeftModel.from_pretrained(
        model,
        str(adapter),
        config=scaled_configuration(adapter, strength),
        use_safetensors=True,
    )
    merged = adapted.merge_and_unload().to(resolve_dtype(None, device)).eval()
    return CohereTranscriber(merged, processor, NANO, device)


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
