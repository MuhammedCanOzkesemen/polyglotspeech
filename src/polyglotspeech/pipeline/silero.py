"""The Silero VAD network (16 kHz) as a plain PyTorch module.

PyTorch 2.16 removed ``torch.jit.load``, which silero-vad 6.3 uses to load its default model
(https://github.com/snakers4/silero-vad/issues/846). The package also contains the same weights as
safetensors and a definition of the network for another framework (``tinygrad_model.py``), which this module follows.
Copyright (c) 2020-present Silero Team, MIT licence: see THIRD_PARTY_NOTICES.md.

CI compares the result with the official ONNX model (scripts/check_silero.py).

Imports torch, so import this module only when it is used.
"""

from __future__ import annotations

from collections.abc import Callable
from importlib import resources
from types import ModuleType
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
from safetensors.torch import load
from torch import nn
from torch.nn import functional

CHUNK_SAMPLES = 512  # one decision every 32 ms
_CONTEXT_SAMPLES = 64  # the end of the previous chunk
_FFT_SAMPLES = 256
_FREQUENCIES = _FFT_SAMPLES // 2 + 1
_WEIGHTS = "silero_vad_16k.safetensors"


def import_silero_vad() -> ModuleType:
    """Import the package without its side effect.

    It limits PyTorch to one thread for the whole process, which would slow down speech
    recognition on a CPU.
    """
    threads = torch.get_num_threads()
    try:
        import silero_vad
    finally:
        torch.set_num_threads(threads)
    module: ModuleType = silero_vad
    return module


class SileroNetwork(nn.Module):
    """Spectrum, four convolutions, one LSTM over the chunks, one probability per chunk.

    The complete recording is processed in one call, so no state is kept between recordings.
    """

    def __init__(self) -> None:
        super().__init__()
        self.stft_conv = nn.Conv1d(1, 2 * _FREQUENCIES, _FFT_SAMPLES, stride=128, bias=False)
        self.conv1 = nn.Conv1d(_FREQUENCIES, 128, 3, padding=1)
        self.conv2 = nn.Conv1d(128, 64, 3, stride=2, padding=1)
        self.conv3 = nn.Conv1d(64, 64, 3, stride=2, padding=1)
        self.conv4 = nn.Conv1d(64, 128, 3, padding=1)
        self.lstm = nn.LSTM(128, 128, batch_first=True)
        self.final_conv = nn.Conv1d(128, 1, 1)

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        """Return the speech probability of every chunk of a one-dimensional waveform."""
        missing = -audio.shape[0] % CHUNK_SAMPLES
        padded = functional.pad(audio, (_CONTEXT_SAMPLES, missing))
        chunks = padded.unfold(0, _CONTEXT_SAMPLES + CHUNK_SAMPLES, CHUNK_SAMPLES).unsqueeze(1)
        x = self.stft_conv(functional.pad(chunks, (0, 64), mode="reflect"))
        x = (x[:, :_FREQUENCIES] ** 2 + x[:, _FREQUENCIES:] ** 2).sqrt()
        for convolution in (self.conv1, self.conv2, self.conv3, self.conv4):
            x = functional.relu(convolution(x))
        x, _ = self.lstm(x.squeeze(-1).unsqueeze(0))
        x = self.final_conv(functional.relu(x).transpose(1, 2))
        return torch.sigmoid(x).flatten()


def load_network() -> Callable[[npt.NDArray[np.float32]], list[float]]:
    """Load the weights of the installed package and return the prediction function (CPU)."""
    import_silero_vad()
    file = resources.files("silero_vad.data").joinpath(_WEIGHTS)
    weights: dict[str, Any] = load(file.read_bytes())
    # The same matrices; nn.LSTM only names them by layer.
    state = {
        f"lstm.{name.removeprefix('lstm_cell.')}_l0" if name.startswith("lstm_cell.") else name: w
        for name, w in weights.items()
    }
    network = SileroNetwork()
    network.load_state_dict(state)
    network.eval()

    def predict(audio: npt.NDArray[np.float32]) -> list[float]:
        with torch.inference_mode():
            probabilities: list[float] = network(torch.tensor(audio)).tolist()
        return probabilities

    return predict
