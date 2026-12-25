"""Time to hand over one block of a microphone, in Python and in C++.

    python native/benchmarks/ring_buffer.py REPORT.json

A browser delivers 128 samples every 2.7 ms at 48 kHz. The slowest calls matter more than the
average: sound is lost only if a call takes too long. "Busy" has a second thread that multiplies
matrices, as a speech model does, and a third that runs plain Python code.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import polyglot_native

from polyglotspeech.pipeline.live_audio import RingBuffer

BLOCK, READ, SECONDS = 128, 26_880, 8.0  # samples written, samples of 560 ms at 48 kHz
PERIOD = BLOCK / 48_000


def matrices(stop: threading.Event) -> None:
    matrix = np.random.default_rng(1).random((600, 600), dtype=np.float32)
    while not stop.is_set():
        matrix @ matrix


def plain_python(stop: threading.Event) -> None:
    while not stop.is_set():
        sum(range(1000))


def measure(buffer: Any, busy: bool) -> dict[str, float]:
    stop = threading.Event()
    threads = [threading.Thread(target=t, args=(stop,)) for t in (matrices, plain_python) if busy]
    for thread in threads:
        thread.start()
    block = np.zeros(BLOCK, dtype=np.float32)
    writes, late = [], []
    start = time.perf_counter()
    for number in range(round(SECONDS / PERIOD)):
        due = start + number * PERIOD
        while (wait := due - time.perf_counter()) > 0:
            time.sleep(wait)
        begin = time.perf_counter()
        buffer.write(block)
        end = time.perf_counter()
        writes.append(end - begin)
        late.append(end - due)
        if buffer.available >= READ:
            buffer.peek(READ)
            buffer.skip(READ)
    stop.set()
    for thread in threads:
        thread.join()
    in_us = {"write": np.array(writes) * 1e6, "from the due time": np.array(late) * 1e6}
    return {
        f"{name}, {label}": round(float(np.quantile(values, q)), 2)
        for name, values in in_us.items()
        for label, q in (("median", 0.5), ("99%", 0.99), ("99.9%", 0.999), ("slowest", 1.0))
    } | {"lost": buffer.lost}


def main() -> int:
    capacity = 5 * 48_000
    report: dict[str, Any] = {"cores": os.cpu_count(), "unit": "microseconds"}
    for busy in (False, True):
        for name, kind in (("python", RingBuffer), ("c++", polyglot_native.RingBuffer)):
            runs = [measure(kind(capacity), busy) for _ in range(3)]
            middle = {key: float(np.median([run[key] for run in runs])) for key in runs[0]}
            report[f"{name}, {'busy' if busy else 'alone'}"] = middle
            print(name, "busy" if busy else "alone", middle)
    Path(sys.argv[1]).write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
