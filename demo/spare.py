"""Transcribes without a GPU, for visitors whose free GPU time is used up.

This is the product as it runs in the container: its own server, in a process of its own that only
this machine can reach. It cannot share the process of the demo: ZeroGPU replaces parts of PyTorch
there, and copies that process whenever it needs a new one for the GPU.
"""

from __future__ import annotations

import atexit
import json
import os
import subprocess
import sys
from collections.abc import Sequence
from http.client import HTTPConnection, HTTPException
from typing import Any

from polyglotspeech.languages import Language

PORT = 8765
# The Space may use 16 processors; some are left for the demo itself.
PROCESSORS = min(12, os.cpu_count() or 1)
# Several visitors may wait for each other. A minute of Turkish needs the longest.
WAIT_SECONDS = 180
ROUTES = {
    Language.POLISH: "cohere-transcribe-2",
    Language.ENGLISH: "cohere-transcribe-2",
    Language.TURKISH: "bitig-large-v1@ctranslate2",
}


class Spare:
    """The product on the processor, reached like any other server."""

    def __init__(self, port: int = PORT) -> None:
        self._port = port

    def start(self, languages: Sequence[Language]) -> None:
        """Start the server. It answers after some minutes, when its models are loaded."""
        command = [sys.executable, "-m", "polyglotspeech", "serve"]
        command += ["--device", "cpu", "--port", str(self._port)]
        for language in languages:
            command += ["--route", f"{language.value}={ROUTES[language]}"]
        kept = {name: value for name, value in os.environ.items() if not name.startswith("SPACE")}
        settings = {"OMP_NUM_THREADS": str(PROCESSORS), "CUDA_VISIBLE_DEVICES": ""}
        process = subprocess.Popen(  # noqa: S603  # nothing in it comes from a visitor
            command, env=kept | settings, stdout=subprocess.DEVNULL
        )
        atexit.register(process.terminate)

    def transcribe(self, recording: bytes, language: Language) -> dict[str, Any] | None:
        """The answer of the product, or None if it is not ready."""
        connection = HTTPConnection("127.0.0.1", self._port, timeout=WAIT_SECONDS)
        try:
            address = f"/api/transcribe?language={language.value}"
            connection.request("POST", address, recording, {"Content-Type": "audio/wav"})
            answer: dict[str, Any] = json.loads(connection.getresponse().read())
        except (OSError, HTTPException, ValueError):
            return None
        finally:
            connection.close()
        return answer | {"device": "CPU"}
