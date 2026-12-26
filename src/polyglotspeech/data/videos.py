"""Short Polish speech from public videos: YODAS-Granary, CC BY 3.0.

Its texts were written by Whisper large-v3 and are partly wrong. The recordings contain voices of
real people, so neither sound nor text belongs into this repository.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from typing import Any

import numpy as np

from polyglotspeech.languages import Language
from polyglotspeech.pipeline.audio import AudioLimits, read_recording
from polyglotspeech.text import normalize

REPO_ID = "espnet/yodas-granary"
REVISION = "969944574ea3f37890beaf67ea651e160cfaf043"
FOLDER = "data/pl000/asr_only/"
# What Whisper is known to write for music and silence at the end of a video.
INVENTED = ("dzięki za oglądanie", "dziękuję za oglądanie", "napisy stworzone", "amara org")
SEED = 26
Row = dict[str, Any]


def read_texts(files: Any = None, first: int | None = None) -> list[Row]:
    """Text, length and video of every recording, without the sound."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    files = files or HfFileSystem()
    paths = sorted(files.glob(f"datasets/{REPO_ID}@{REVISION}/{FOLDER}*.parquet"))
    rows: list[Row] = []
    for path in paths[:first]:
        with files.open(path, "rb") as stream:
            table = pq.read_table(stream, columns=["duration", "text", "original_audio_id"])
        for number, row in enumerate(table.to_pylist()):
            words = normalize(row["text"] or "", Language.POLISH)
            rows.append(row | {"file": path, "row": number, "words": words})
    return rows


def useful(rows: Sequence[Row], per_video: int = 20, per_text: int = 5) -> list[Row]:
    """Spoken sentences of many videos: no number, no known invention, nothing too fast or slow."""
    order = np.random.default_rng(SEED).permutation(len(rows))
    of_video: Counter[str] = Counter()
    of_text: Counter[str] = Counter()
    kept = []
    for place in order:
        row = rows[place]
        words, seconds = row["words"].split(), row["duration"]
        if not words or not 0.4 <= seconds <= 30 or not 0.5 <= len(words) / seconds <= 5:
            continue
        if re.search(r"\d", row["words"]) or any(text in row["words"] for text in INVENTED):
            continue
        video = row["original_audio_id"]
        if of_video[video] >= per_video or of_text[row["words"]] >= per_text:
            continue
        of_video[video] += 1
        of_text[row["words"]] += 1
        kept.append(row)
    return kept


def with_sound(rows: Sequence[Row], files: Any = None) -> list[Row]:
    """The same rows with their sound at 16 kHz, read from as few parts of the files as possible."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    files = files or HfFileSystem()
    chosen: dict[str, dict[int, Row]] = defaultdict(dict)
    for row in rows:
        chosen[row["file"]][row["row"]] = row
    sounds = {}
    for path, wanted in chosen.items():
        with files.open(path, "rb") as stream:
            file, start = pq.ParquetFile(stream), 0
            for group in range(file.num_row_groups):
                size = file.metadata.row_group(group).num_rows
                places = [n for n in wanted if start <= n < start + size]
                if places:
                    column = file.read_row_group(group, columns=["audio"])["audio"]
                    for n in places:
                        sounds[path, n] = read_recording(
                            column[n - start].as_py()["bytes"], AudioLimits(max_seconds=60)
                        )
                start += size
    return [row | {"audio": sounds[row["file"], row["row"]]} for row in rows]
