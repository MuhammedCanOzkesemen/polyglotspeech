"""Hands live sound from the thread that receives it to the thread that recognises it.

The optional package in ``native/`` has the same class in C++. This one needs no compiler, and its
tests define what both have to do.
"""

from __future__ import annotations

import threading

import numpy as np
import numpy.typing as npt


class RingBuffer:
    """Samples in the order in which they came. One thread writes and one other thread reads.

    If the reader is too slow, new sound does not fit. It is left out and counted in ``lost``, so
    that the caller can say so, instead of getting a text with a silent gap.
    """

    def __init__(self, capacity: int) -> None:
        if capacity < 1:
            raise ValueError("The capacity must be positive")
        self._samples = np.zeros(capacity, dtype=np.float32)
        self._start = 0
        self._count = 0
        self._lost = 0
        self._lock = threading.Lock()

    def write(self, sound: npt.NDArray[np.float32]) -> int:
        """Add samples and return how many of them fitted."""
        if sound.ndim != 1:
            raise ValueError("Expected mono sound with one dimension")
        with self._lock:
            count = min(sound.size, self._samples.size - self._count)
            place = (self._start + self._count) % self._samples.size
            first = min(count, self._samples.size - place)
            self._samples[place : place + first] = sound[:first]
            self._samples[: count - first] = sound[first:count]
            self._count += count
            self._lost += sound.size - count
        return count

    def peek(self, count: int) -> npt.NDArray[np.float32] | None:
        """A copy of the oldest samples, or None if there are not enough. They stay."""
        with self._lock:
            if count > self._count:
                return None
            first = min(count, self._samples.size - self._start)
            return np.concatenate(
                [self._samples[self._start : self._start + first], self._samples[: count - first]]
            )

    def skip(self, count: int) -> int:
        """Give back the oldest samples and return how many there were."""
        with self._lock:
            count = min(count, self._count)
            self._start = (self._start + count) % self._samples.size
            self._count -= count
        return count

    @property
    def available(self) -> int:
        return self._count

    @property
    def capacity(self) -> int:
        return self._samples.size

    @property
    def lost(self) -> int:
        return self._lost
