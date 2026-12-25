"""The waiting time of every Turkish engine on one and the same machine.

The jobs of ``turkish_latency_study.py`` run on different processors, so their texts can be compared
but their times cannot. Here all engines take turns on a few recordings.

    python scripts/turkish_speed_study.py REPORT.jsonl
"""

from __future__ import annotations

import gc
import json
import sys
import time
from itertools import islice
from pathlib import Path
from statistics import median

from turkish_latency_study import RATE, bitig, clips, seda, whisper_cpp

SENTENCES = 6
ENGINES = {
    "bitig-fp32-30": lambda: bitig("fp32", "30"),
    "bitig-int8-30": lambda: bitig("int8", "30"),
    "bitig-int8-fit": lambda: bitig("int8", "fit"),
    "cpp-q8_0-30": lambda: whisper_cpp("q8_0", "30"),
    "cpp-q5_0-30": lambda: whisper_cpp("q5_0", "30"),
    "cpp-q8_0-fit": lambda: whisper_cpp("q8_0", "fit"),
    "seda-fast": lambda: seda("fast"),
    "seda-balanced": lambda: seda("balanced"),
    "seda-final": lambda: seda("final"),
}


def main() -> int:
    # Sentences, half as many broadcasts, and three short answers.
    chosen = list(islice(clips(SENTENCES), SENTENCES + SENTENCES // 2 + 3))
    rows = []
    for engine, load in ENGINES.items():
        transcribe = load()
        transcribe(chosen[0][2])  # the first call is slower
        for kind, name, audio, _ in chosen:
            begin = time.perf_counter()
            result = transcribe(audio)
            seconds = result.get("seconds", time.perf_counter() - begin)
            rows.append(
                {
                    "engine": engine,
                    "kind": "answer" if kind == "answer" else "speech",
                    "name": name,
                    "audio_seconds": round(audio.size / RATE, 2),
                    "seconds": round(seconds, 2),
                    "encoding": result.get("encoding"),
                }
            )
        del transcribe
        gc.collect()
        for kind in ("speech", "answer"):
            part = [row for row in rows if row["engine"] == engine and row["kind"] == kind]
            times = [row["seconds"] for row in part]
            audio_seconds = median(row["audio_seconds"] for row in part)
            print(
                f"SPEED {engine} | {kind} | {len(part)} clips of {audio_seconds} s"
                f" | median {median(times)} s | longest {max(times)} s",
                flush=True,
            )
    output = Path(sys.argv[1])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
