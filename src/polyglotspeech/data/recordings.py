"""Read recordings of our own voice, made with tools/recorder.html (experiment C2).

They are personal data. They stay outside the repository, and nothing here prints or logs a text.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from polyglotspeech.data.fleurs import FleursFormatError
from polyglotspeech.languages import Language

SESSION_FILE = "session.json"
ROOM = "room"  # nobody speaks
KINDS = ("sentence", "short", "quiet", "free", ROOM)
DEVICES = ("headset", "laptop", "phone", "headset-processed", "laptop-processed")
_FILE = re.compile(r"[a-z0-9-]+\.[a-z-]+\.wav")


@dataclass(frozen=True, slots=True)
class Take:
    """One recording. The reference is left out of ``repr``, so it cannot reach a log."""

    id: str
    kind: str
    device: str
    language: Language | None  # None if nobody speaks
    reference: str = field(repr=False)
    path: Path = field(repr=False)
    moment: tuple[float, float] | None = None  # the same for devices that recorded together


def load_session(folder: Path) -> list[Take]:
    """The recordings of a folder, as listed in its session file.

    Raises:
        FleursFormatError: If the session file or a recording is missing or not as expected.
    """
    try:
        session = json.loads((folder / SESSION_FILE).read_text(encoding="utf-8"))
        takes = [_take(folder, entry) for entry in session["takes"]]
    except OSError as error:
        raise FleursFormatError(f"The folder has no readable {SESSION_FILE}") from error
    except (KeyError, TypeError, ValueError) as error:
        raise FleursFormatError(f"{SESSION_FILE} is not as expected: {error}") from error
    if not takes:
        raise FleursFormatError(f"{SESSION_FILE} lists no recordings")
    return takes


def _take(folder: Path, entry: dict[str, Any]) -> Take:
    kind, device, name = entry["kind"], entry["device"], entry["file"]
    if kind not in KINDS or device not in DEVICES:
        raise ValueError("unknown kind or device")
    # Also keeps a changed session file from reading anything outside the folder.
    if not _FILE.fullmatch(name) or not (folder / name).is_file():
        raise ValueError("a recording is missing")
    return Take(
        id=str(entry["id"]),
        kind=kind,
        device=device,
        language=None if kind == ROOM else Language(entry["language"]),
        reference=str(entry["reference"]).strip(),
        path=folder / name,
        moment=(float(entry["run"]), float(entry["start"])),
    )
