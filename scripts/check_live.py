"""Use the running product like its page does, and measure what live text costs and gives.

    polyglotspeech serve --route pl=cohere-transcribe-2 --live pl
    python scripts/check_live.py OUTPUT.json [RECORDINGS]

Public Polish recordings (FLEURS validation) are played in real time, each once with and once
without live text, in turns. The limits are in docs/live-text.md. The output has no texts.
"""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, wait
from http.client import HTTPConnection
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from polyglotspeech.data import Split, download_split, iter_samples
from polyglotspeech.eval.system import Request
from polyglotspeech.languages import Language
from polyglotspeech.pipeline.live import LIVE_EVERY_SECONDS, LIVE_UNTIL_SECONDS

ADDRESS = ("127.0.0.1", 8000)
RATE = 16_000
OK = 200


def ask(path: str, audio: npt.NDArray[np.float32]) -> tuple[int, dict[str, Any]]:
    connection = HTTPConnection(*ADDRESS, timeout=300)
    body = Request.from_audio(audio, Language.POLISH).recording
    headers = {"Content-Type": "audio/wav"}
    connection.request("POST", f"/api/{path}?language=pl", body, headers)
    response = connection.getresponse()
    answer = json.loads(response.read())
    connection.close()
    return response.status, answer


def speak(audio: npt.NDArray[np.float32], live: bool) -> dict[str, Any]:
    """Play one recording. The times are seconds since the button was pressed."""
    end = audio.size / RATE
    asked = 0.0
    attempts: list[float] = []
    failed, first = 0, None
    started = time.perf_counter()

    def now() -> float:
        return time.perf_counter() - started

    with ThreadPoolExecutor(1) as pool:
        while live:
            due = max(now(), asked + LIVE_EVERY_SECONDS)
            if due >= end or due > LIVE_UNTIL_SECONDS:
                break
            time.sleep(max(0.0, due - now()))
            asked = min(now(), end)
            attempt = pool.submit(ask, "live", audio[: int(asked * RATE)])
            wait([attempt], timeout=max(0.0, end - now()))
            if not attempt.done():
                break  # the person has finished: the page no longer waits for it
            status, answer = attempt.result()
            attempts.append(now() - asked)
            failed += status != OK
            if first is None and answer.get("text"):
                first = now()
        time.sleep(max(0.0, end - now()))
        status, final = ask("transcribe", audio)
        waited = now() - end
    if status != OK:
        raise RuntimeError(f"No final text: {final['code']}")
    return {
        "text": final["text"],
        "waited": waited,
        "first": first,
        "attempts": attempts,
        "failed": failed,
    }


def _typical(values: list[float]) -> list[float] | None:
    """Median and 95%."""
    return [round(float(x), 2) for x in np.percentile(values, [50, 95])] if values else None


def main(output: Path, recordings: int) -> None:
    path = download_split(Language.POLISH, Split.VALIDATION)
    samples = list(iter_samples(path, Language.POLISH, limit=recordings))
    for request in ("transcribe", "live"):  # the first call of a model is slower
        ask(request, samples[0].audio[: 5 * RATE])
    rows = []
    for number, sample in enumerate(samples):
        audio = sample.audio
        order = (True, False) if number % 2 else (False, True)
        played = {live: speak(audio, live) for live in order}
        with_live, without = played[True], played[False]
        onset = int(np.argmax(np.abs(audio) > 0.1 * np.abs(audio).max())) / RATE
        first = with_live["first"]
        rows.append(
            {
                "seconds": round(audio.size / RATE, 2),
                "first_text": None if first is None else first - onset,
                "attempts": with_live["attempts"],
                "failed": with_live["failed"],
                "waited": with_live["waited"],
                "waited_without": without["waited"],
                "same_text": with_live["text"] == without["text"],
            }
        )
        print(rows[-1], flush=True)
    result = {
        "recordings": len(rows),
        "without_live_text": sum(row["first_text"] is None for row in rows),
        "failed_attempts": sum(row["failed"] for row in rows),
        "different_final_texts": sum(not row["same_text"] for row in rows),
        "first_text": _typical([r["first_text"] for r in rows if r["first_text"] is not None]),
        "attempt": _typical([seconds for row in rows for seconds in row["attempts"]]),
        "final_text": _typical([row["waited"] for row in rows]),
        "final_text_without": _typical([row["waited_without"] for row in rows]),
        "extra_wait": _typical([row["waited"] - row["waited_without"] for row in rows]),
    }
    first_text, extra = result["first_text"], result["extra_wait"]
    result["limits"] = {
        "no attempt failed": result["failed_attempts"] == 0,
        "the final text is the same": result["different_final_texts"] == 0,
        "first text, median at most 2 s": first_text is not None and first_text[0] <= 2,
        "first text, 95% at most 3 s": first_text is not None and first_text[1] <= 3,
        "extra wait, median at most 0.5 s": extra is not None and extra[0] <= 0.5,
    }
    print(json.dumps(result, indent=2))
    output.write_text(json.dumps(result | {"rows": rows}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 40)
