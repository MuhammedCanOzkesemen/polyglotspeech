from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pytest

from polyglotspeech.data import acoustics as module
from polyglotspeech.data.acoustics import AcousticLibrary
from tests.conftest import encode_wav


def test_only_usable_noises_and_rooms_are_listed(acoustics: AcousticLibrary) -> None:
    assert [Path(name).stem for name in acoustics.noises] == ["noise-0", "noise-1", "noise-2"]
    assert len(acoustics.room_noises) == 1
    # Both recordings from the office belong to one room, so it is not drawn twice as often.
    assert [len(room) for room in acoustics.rooms] == [2, 2]


def test_only_the_first_microphone_is_read(acoustics: AcousticLibrary) -> None:
    response = acoustics.read(acoustics.rooms[0][0])
    assert response.shape == (4_000,)
    assert int(np.argmax(response)) == 100


def test_an_unexpected_archive_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "other.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("readme", "text")
    with pytest.raises(ValueError, match="does not contain"):
        AcousticLibrary(path)


def test_another_sampling_rate_is_refused(acoustics: AcousticLibrary, tmp_path: Path) -> None:
    with zipfile.ZipFile(tmp_path / "rirs_noises.zip", "a") as archive:
        archive.writestr("slow.wav", encode_wav(1.0, sample_rate=8_000))
    with pytest.raises(ValueError, match="8000 Hz"):
        AcousticLibrary(tmp_path / "rirs_noises.zip").read("slow.wav")


def test_the_download_is_pinned(acoustics: AcousticLibrary, tmp_path: Path) -> None:
    requested: dict[str, str] = {}

    def download(**options: str) -> str:
        requested.update(options)
        return str(tmp_path / "rirs_noises.zip")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(module, "hf_hub_download", download)
        assert module.load_acoustics().noises == acoustics.noises
    assert requested["revision"] == module.ACOUSTICS_REVISION
