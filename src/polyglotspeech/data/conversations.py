"""Read English conversations: AMI meetings and accented speech from EdAcc, validation only.

* **AMI** (Carletta, 2007; CC BY 4.0): the same meeting segments from a headset and from a
  microphone on the table, so the pair shows what distance costs.
* **EdAcc** (Sanabria et al., 2023; CC BY-SA 4.0): conversations with many accents of English.

Neighbouring segments of one speaker are alike and a few speakers talk most of the time. So the
segments are drawn in turn from every speaker, once and with a fixed seed.
"""

from __future__ import annotations

import io
import re
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import hf_hub_download

from polyglotspeech.data.fleurs import FleursFormatError, decode_audio, parquet_errors
from polyglotspeech.languages import Language
from polyglotspeech.text import normalize

SAMPLE_RATE = 16_000
SEED = 20_261_224
SEGMENTS = 1_000
# One wrong word in such a short segment means a WER of 100%, so they are reported separately.
SHORT_SECONDS = 1.0
SHORT_SEGMENTS = 200
MAX_SECONDS = 30.0

# Applied to references and transcripts. An empty replacement removes the word: Whisper leaves
# hesitations out on purpose, and that is style rather than accuracy.
SPOKEN_WORDS = {
    **dict.fromkeys(("uh", "um", "uhm", "hm", "hmm", "mm", "mmm", "mhm", "huh", "er", "erm"), ""),
    "ok": "okay",
}

_MARKER = re.compile(r"<[^>]*>")  # sounds such as <LAUGH>
# Not to be scored, or somebody says words that the transcript does not contain.
_NOT_SCORED = re.compile(r"IGNORE_TIME_SEGMENT_IN_SCORING|<(?:OVERLAP|FOREIGN|NO-SPEECH)>", re.I)


@dataclass(frozen=True, slots=True)
class ConversationSet:
    """Where a set is, and which columns hold what."""

    repo_id: str
    revision: str
    files: tuple[str, ...]
    speaker: str
    group: str | None = None
    # Columns that identify a segment in every version of the recording. Without them the place
    # in the files does.
    key: tuple[str, ...] = ()
    times: tuple[str, str] | None = None  # start and end; otherwise the audio is measured


def _ami(microphone: str) -> ConversationSet:
    return ConversationSet(
        repo_id="edinburghcstr/ami",
        revision="46f28f2503e2ec48f8867a84eef356c70476beab",
        files=tuple(f"{microphone}/validation-{i:05d}-of-00005.parquet" for i in range(5)),
        speaker="speaker_id",
        key=("meeting_id", "speaker_id", "begin_time", "end_time"),
        times=("begin_time", "end_time"),
    )


AMI_HEADSET = _ami("ihm")
AMI_TABLE = _ami("sdm")
EDACC = ConversationSet(
    repo_id="edinburghcstr/edacc",
    revision="d9ae7bd344f0562b766ec93ee5ce8f2f9568ce66",
    files=tuple(
        f"data/validation-{i:05d}-of-00006-{suffix}.parquet"
        for i, suffix in enumerate(
            (
                "17ec18f4d1c3d587",
                "6f3978e4f6163671",
                "5a1d86079a8c9228",
                "b26008b096562d41",
                "8cad96ca1a653334",
                "976f2f011d30d486",
            )
        )
    ),
    speaker="speaker",
    group="accent",
)


@dataclass(frozen=True, slots=True)
class ConversationSample:
    """One segment. ``row_index`` is its place in the whole set, equal for both microphones."""

    row_index: int
    sample_id: int  # the speaker's number: the bootstrap resamples speakers
    audio: npt.NDArray[np.float32]
    raw_transcription: str
    group: str | None = None  # the accent
    speaker_id: str | None = None  # stays empty: the bootstrap would keep every speaker fixed
    position: int | None = None

    @property
    def duration_seconds(self) -> float:
        """Duration of the audio in seconds."""
        return len(self.audio) / SAMPLE_RATE


@dataclass(frozen=True, slots=True)
class _Segment:
    key: tuple[Any, ...]
    place: int
    speaker: str
    group: str | None
    text: str
    seconds: float


def download_conversations(source: ConversationSet) -> list[Path]:
    """Download the validation files at the pinned revision (1.4 to 3.3 GB)."""
    return [
        Path(
            hf_hub_download(
                repo_id=source.repo_id,
                filename=name,
                repo_type="dataset",
                revision=source.revision,
            )
        )
        for name in source.files
    ]


def iter_conversation_samples(
    source: ConversationSet, paths: Sequence[Path], limit: int | None = None
) -> Iterator[ConversationSample]:
    """Yield the drawn segments in a fixed order.

    Raises:
        FleursFormatError: If a file or a segment has an unexpected format.
    """
    return islice(_samples(source, paths), limit)


def replace_words(text: str, replacements: Mapping[str, str]) -> str:
    """Replace whole words of a normalised text."""
    words = (replacements.get(word, word) for word in text.split())
    return " ".join(word for word in words if word)


def _rows(paths: Sequence[Path], columns: Sequence[str]) -> Iterator[tuple[int, dict[str, Any]]]:
    place = 0
    for path in paths:
        with parquet_errors(path):
            file = pq.ParquetFile(path)
            missing = set(columns) - set(file.schema_arrow.names)
            if missing:
                raise FleursFormatError(
                    f"{path.name} is missing columns: {', '.join(sorted(missing))}"
                )
        batches = file.iter_batches(batch_size=64, columns=list(columns))
        while True:
            with parquet_errors(path):
                batch = next(batches, None)
            if batch is None:
                break
            for row in batch.to_pylist():
                yield place, row
                place += 1


def _seconds(source: ConversationSet, row: dict[str, Any]) -> float:
    if source.times:
        start, end = (float(row[name]) for name in source.times)
        return end - start
    try:
        return float(sf.info(io.BytesIO(row["audio"]["bytes"])).duration)
    except (sf.LibsndfileError, RuntimeError, TypeError) as error:
        raise FleursFormatError("Audio bytes could not be decoded") from error


def _segments(source: ConversationSet, paths: Sequence[Path]) -> list[_Segment]:
    """Every segment that can be scored, without its audio."""
    columns = {"text", source.speaker, *source.key}
    if source.group:
        columns.add(source.group)
    if not source.times:
        columns.add("audio")
    segments = []
    for place, row in _rows(paths, sorted(columns)):
        text = str(row["text"] or "")
        if _NOT_SCORED.search(text):
            continue
        text = _MARKER.sub(" ", text).strip()
        if not replace_words(normalize(text, Language.ENGLISH), SPOKEN_WORDS):
            continue
        seconds = _seconds(source, row)
        if 0 < seconds <= MAX_SECONDS:
            segments.append(
                _Segment(
                    key=tuple(row[name] for name in source.key) or (place,),
                    place=place,
                    speaker=str(row[source.speaker]),
                    group=str(row[source.group]) if source.group else None,
                    text=text,
                    seconds=seconds,
                )
            )
    return sorted(segments, key=lambda segment: segment.key)


def _draw(segments: Sequence[_Segment], count: int, rng: np.random.Generator) -> set[int]:
    """Places of the drawn segments: one from every speaker in turn until there are enough."""
    by_speaker: dict[str, list[int]] = defaultdict(list)
    for segment in segments:
        by_speaker[segment.speaker].append(segment.place)
    queues = [rng.permutation(by_speaker[speaker]).tolist() for speaker in sorted(by_speaker)]
    turns = max(map(len, queues), default=0)
    order = [queue[turn] for turn in range(turns) for queue in queues if turn < len(queue)]
    return set(order[:count])


def _samples(source: ConversationSet, paths: Sequence[Path]) -> Iterator[ConversationSample]:
    segments = _segments(source, paths)
    rng = np.random.default_rng(SEED)
    short = [segment for segment in segments if segment.seconds < SHORT_SECONDS]
    drawn = _draw([s for s in segments if s.seconds >= SHORT_SECONDS], SEGMENTS, rng)
    drawn |= _draw(short, SHORT_SEGMENTS, rng)

    recordings = {
        place: row["audio"]["bytes"] for place, row in _rows(paths, ["audio"]) if place in drawn
    }
    speakers = {name: i for i, name in enumerate(sorted({s.speaker for s in segments}))}
    for index, segment in enumerate(segments):
        if segment.place in drawn:
            yield ConversationSample(
                row_index=index,
                sample_id=speakers[segment.speaker],
                audio=_decode(recordings.pop(segment.place)),
                raw_transcription=segment.text,
                group=segment.group,
            )


def _decode(recording: bytes) -> npt.NDArray[np.float32]:
    from polyglotspeech.pipeline.audio import resample  # the pipeline imports this package

    audio, sample_rate = decode_audio(recording)
    return resample(audio, sample_rate, SAMPLE_RATE)
