"""English commands to a voice assistant: SLURP, development part.

Texts CC BY 4.0, recordings CC BY-NC 4.0, so they are used to evaluate and never to train. The
Polish commands of Speech-MASSIVE are translations of the same collection.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any

from polyglotspeech.eval.entities import plain_text

SLURP_REVISION = "8eb16545762be97ace75334109d73824217311f1"
_REPOSITORY = "https://raw.githubusercontent.com/pswietojanski/slurp"
SLURP_TEXTS = f"{_REPOSITORY}/{SLURP_REVISION}/dataset/slurp"
SLURP_AUDIO = "https://zenodo.org/records/4274930/files/slurp_real.tar.gz"
SLURP_AUDIO_MD5 = "9efc0f058ced47bf5131c7cb2cade513"


@dataclass(frozen=True, slots=True)
class SlurpCommand:
    marked: str  # the text with entities as in "wake me [date : tomorrow]"
    speaker_id: str
    recording: str  # name of the file with the headset


def read_slurp(lines: Iterable[str], metadata: Mapping[str, Any]) -> Iterator[SlurpCommand]:
    """The first recording of every sentence that was made with a headset.

    A sentence without one is left out, and one whose marks do not belong to its text.
    """
    speakers = {
        name: str(recording["usrid"])
        for entry in metadata.values()
        for name, recording in entry["recordings"].items()
    }
    for line in lines:
        row = json.loads(line)
        names = [found["file"] for found in row["recordings"] if "headset" in found["file"]]
        if names and plain_text(row["sentence_annotation"]) == " ".join(row["sentence"].split()):
            yield SlurpCommand(row["sentence_annotation"], speakers[names[0]], names[0])
