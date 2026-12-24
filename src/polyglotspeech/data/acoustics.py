"""Real noises and rooms from RIRS_NOISES (Ko et al., 2017; OpenSLR 28; Apache 2.0).

The archive is read without unpacking it. OpenSLR has no revisions, so a copy on the Hugging Face
Hub is pinned. It has the size of the original and the checksum of a second, independent copy.
"""

from __future__ import annotations

import io
import re
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import numpy.typing as npt
import soundfile as sf
from huggingface_hub import hf_hub_download

ACOUSTICS_REPO_ID = "EaseZh/rirs_noises"
ACOUSTICS_REVISION = "db444a693a1d7eee01d7d70e05bb4b0327511700"
SAMPLE_RATE = 16_000
MIN_NOISE_SECONDS = 5.0

_POINT_NOISE = re.compile(r".*/pointsource_noises/[^/]+\.wav")
_ROOM_NOISE = re.compile(r".*/real_rirs_isotropic_noises/[^/]*_noise_[^/]*\.wav")
# Rooms of the REVERB challenge, and rooms recorded through a phone in the hand or on the table
# (Aachen). The other responses are from dummy heads, microphone circles and an anechoic room.
_ROOM = re.compile(r".*/(?:RVB2014_type\d_rir_([a-z]+\d)|air_type1_air_phone_(?:bt_)?([a-z]+))")


class AcousticLibrary:
    """Noises and room responses of the archive, by name."""

    def __init__(self, path: Path) -> None:
        self._archive = zipfile.ZipFile(path)
        rooms: dict[str, list[str]] = defaultdict(list)
        self.noises: list[str] = []
        self.room_noises: list[str] = []
        for entry in sorted(self._archive.infolist(), key=lambda entry: entry.filename):
            name = entry.filename
            if _POINT_NOISE.fullmatch(name):
                if entry.file_size >= MIN_NOISE_SECONDS * SAMPLE_RATE * 2:  # 16 bit, mono
                    self.noises.append(name)
            elif _ROOM_NOISE.fullmatch(name):
                self.room_noises.append(name)
            elif name.endswith(".wav") and (match := _ROOM.match(name)):
                rooms[match[1] or match[2]].append(name)
        self.rooms = [rooms[room] for room in sorted(rooms)]
        if not (self.noises and self.room_noises and self.rooms):
            raise ValueError(f"{path.name} does not contain the expected noises and rooms")

    def read(self, name: str) -> npt.NDArray[np.float32]:
        """The first channel of a recording. Several channels are microphones, not a mix."""
        with sf.SoundFile(io.BytesIO(self._archive.read(name))) as file:
            if file.samplerate != SAMPLE_RATE:
                raise ValueError(f"{name} has {file.samplerate} Hz, expected {SAMPLE_RATE} Hz")
            audio: npt.NDArray[np.float32] = file.read(dtype="float32", always_2d=True)[:, 0]
        return audio


def load_acoustics() -> AcousticLibrary:
    """Download the archive (1.3 GB) at the pinned revision and open it."""
    return AcousticLibrary(
        Path(
            hf_hub_download(
                repo_id=ACOUSTICS_REPO_ID,
                filename="rirs_noises.zip",
                repo_type="dataset",
                revision=ACOUSTICS_REVISION,
            )
        )
    )
