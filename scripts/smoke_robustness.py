"""Read the data of experiment C1 as the notebook will, on a CPU.

Unit tests use small files with the same format. This script checks what they cannot: that the
pinned files exist and have that format, that the draw is as large and as balanced as planned,
that both AMI microphones give the same segments, and what the real voice detection does with
recorded sounds. It is a functional check, not an evaluation.
"""

from __future__ import annotations

import sys
from collections import Counter
from statistics import median

import numpy as np

from polyglotspeech.data import (
    AMI_HEADSET,
    AMI_TABLE,
    EDACC,
    ConversationSample,
    ConversationSet,
    Split,
    download_conversations,
    download_split,
    iter_conversation_samples,
    iter_samples,
    load_acoustics,
)
from polyglotspeech.data.conversations import SEGMENTS, SHORT_SEGMENTS
from polyglotspeech.eval.conditions import CONDITIONS, degrade
from polyglotspeech.eval.robustness import recorded_clips, rms
from polyglotspeech.languages import Language
from polyglotspeech.pipeline import SileroDetector


def _read(name: str, source: ConversationSet) -> list[ConversationSample]:
    samples = list(iter_conversation_samples(source, download_conversations(source)))
    seconds = [sample.duration_seconds for sample in samples]
    speakers = Counter(sample.sample_id for sample in samples)
    print(
        f"{name}: {len(samples)} segments, {sum(seconds) / 60:.0f} min, "
        f"{min(seconds):.2f} to {max(seconds):.1f} s (median {median(seconds):.1f}), "
        f"{len(speakers)} speakers with {min(speakers.values())} to {max(speakers.values())}"
    )
    if groups := Counter(sample.group for sample in samples if sample.group):
        print(f"  {len(groups)} accents: {groups.most_common()}")
    return samples


def main() -> int:
    problems = []
    headset, table = _read("AMI headset", AMI_HEADSET), _read("AMI table", AMI_TABLE)
    edacc = _read("EdAcc", EDACC)
    for name, samples in (("AMI", table), ("EdAcc", edacc)):
        if len(samples) != SEGMENTS + SHORT_SEGMENTS:
            problems.append(f"{name} has {len(samples)} segments")
    if [(s.row_index, s.raw_transcription) for s in headset] != [
        (s.row_index, s.raw_transcription) for s in table
    ]:
        problems.append("the AMI microphones have different segments")

    library = load_acoustics()
    print(
        f"RIRS_NOISES: {len(library.noises)} noises, {len(library.room_noises)} room noises, "
        f"{sum(map(len, library.rooms))} responses of {len(library.rooms)} rooms"
    )
    samples = list(
        iter_samples(download_split(Language.POLISH, Split.VALIDATION), Language.POLISH, limit=40)
    )
    detector = SileroDetector.load()
    for name, condition in CONDITIONS.items():
        audios = [sample.audio for sample in degrade(samples, condition, library)]
        found = [sum(segment.seconds for segment in detector.detect(audio)) for audio in audios]
        total = sum(sample.duration_seconds for sample in samples)
        levels = [20 * np.log10(rms(audio)) for audio in audios]
        print(
            f"{name}: level {median(levels):.1f} dBFS, speech in {sum(found) / total:.0%} of the "
            f"audio, none in {sum(not seconds for seconds in found)} of {len(audios)}"
        )
        if not all(np.isfinite(audio).all() and np.abs(audio).max() <= 1 for audio in audios):
            problems.append(f"{name}: unusable audio")

    clips = recorded_clips(library)
    heard = Counter(clip.kind for clip in clips if detector.detect(clip.audio))
    print(f"recorded sounds: {len(clips)} clips, taken for speech: {dict(heard)}")
    if len(clips) != 200:
        problems.append(f"{len(clips)} recorded clips")

    for problem in problems:
        print(f"error: {problem}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
