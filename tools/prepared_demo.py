"""The public demo without its GPU models, for two checks.

    python tools/prepared_demo.py FOLDER ORIGIN
    python tools/prepared_demo.py FOLDER refused

FOLDER is what scripts/build_demo.sh made. ORIGIN is a site that may show the demo in a frame, as
Hugging Face does; every recording then gets a prepared answer. With "refused", every visitor has
used up the free GPU time, so the real models answer on the processor (demo/spare.py). Only a
recording below one second still gets a GPU, with a prepared answer. Everything else is the real
demo: the page, Gradio and the protection before it.
"""

from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any


def main() -> None:
    """Replace the models, then start the demo as Hugging Face does."""
    folder, origin = sys.argv[1:]
    sys.path.insert(0, folder)
    import spaces
    from spaces.zero import ZeroGPUQuotaExceeded

    import front
    from polyglotspeech.asr.cohere import CohereTranscriber
    from polyglotspeech.asr.whisper import WhisperTranscriber
    from polyglotspeech.pipeline import SpeechPipeline
    from polyglotspeech.pipeline.audio import read_recording
    from polyglotspeech.pipeline.core import Transcription

    def prepared(_: Any, recording: bytes, language: Any) -> Transcription:
        read_recording(recording)  # it has to arrive unharmed
        return Transcription("Evet.", language, 2.0, 0.8, 1, (), {"transcribe": 0.4})

    def refuse(recording: bytes, _: Any) -> dict[str, Any]:
        if len(recording) < 32_000:  # one second in 16 kHz
            return {"text": "GPU"}
        raise ZeroGPUQuotaExceeded("... your ZeroGPU quota (30s requested vs. 12s left). ...")

    if origin == "refused":
        spaces.GPU = lambda **_: lambda _task: refuse
        os.environ["DEMO_SPARE"] = "1"
    else:
        front.FRAMES += f" {origin}"
    for transcriber in (CohereTranscriber, WhisperTranscriber):
        transcriber.from_pretrained = staticmethod(lambda model: SimpleNamespace(model=model))
    SpeechPipeline.transcribe = prepared
    runpy.run_path(str(Path(folder) / "app.py"), run_name="__main__")


if __name__ == "__main__":
    main()
