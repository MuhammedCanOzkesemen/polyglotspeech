"""What a ring buffer has to do. The C++ one runs the same tests where it is installed."""

from __future__ import annotations

import importlib
import importlib.util
import threading
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from polyglotspeech.pipeline.live_audio import RingBuffer

NATIVE = "polyglot_native"


@pytest.fixture(params=["python", "native"])
def buffer_type(request: pytest.FixtureRequest) -> Any:
    if request.param == "python":
        return RingBuffer
    if importlib.util.find_spec(NATIVE) is None:
        pytest.skip("the C++ package is not installed")
    return importlib.import_module(NATIVE).RingBuffer


def _numbers(count: int, first: int = 0) -> npt.NDArray[np.float32]:
    return np.arange(first, first + count, dtype=np.float32)


def test_blocks_can_overlap(buffer_type: Any) -> None:
    buffer = buffer_type(5)
    assert buffer.write(_numbers(4)) == 4
    assert buffer.peek(3).tolist() == [0, 1, 2]
    assert buffer.skip(2) == 2
    assert buffer.write(_numbers(3, 4)) == 3  # over the end of the memory
    assert buffer.peek(5).tolist() == [2, 3, 4, 5, 6]
    assert buffer.peek(6) is None
    assert (buffer.available, buffer.capacity, buffer.lost) == (5, 5, 0)


def test_sound_that_does_not_fit_is_counted(buffer_type: Any) -> None:
    buffer = buffer_type(4)
    assert buffer.write(_numbers(6)) == 4
    assert buffer.write(_numbers(1)) == 0
    assert buffer.lost == 3
    assert buffer.peek(4).tolist() == [0, 1, 2, 3]
    assert buffer.skip(9) == 4


def test_wrong_input_is_refused(buffer_type: Any) -> None:
    with pytest.raises(ValueError, match="positive"):
        buffer_type(0)
    with pytest.raises(ValueError, match="mono"):
        buffer_type(4).write(np.zeros((2, 2), dtype=np.float32))


def test_a_block_is_a_copy(buffer_type: Any) -> None:
    buffer = buffer_type(4)
    buffer.write(_numbers(4))
    block = buffer.peek(4)
    buffer.skip(4)
    buffer.write(_numbers(4, 100))
    assert block.tolist() == [0, 1, 2, 3]


def test_random_use_behaves_like_a_list(buffer_type: Any) -> None:
    rng = np.random.default_rng(3)
    buffer, expected, written, lost = buffer_type(97), list[float](), 0, 0
    for _ in range(3000):
        size = int(rng.integers(0, 60))
        if rng.random() < 0.5:
            sound = _numbers(size, written)
            fitted = min(size, 97 - len(expected))
            assert buffer.write(sound) == fitted
            expected += sound[:fitted].tolist()
            written, lost = written + size, lost + size - fitted
        else:
            block = buffer.peek(size)
            assert (block is None) == (size > len(expected))
            assert block is None or block.tolist() == expected[:size]
            assert buffer.skip(size) == min(size, len(expected))
            del expected[:size]
        assert (buffer.available, buffer.lost) == (len(expected), lost)


def test_two_threads_mix_nothing_up(buffer_type: Any) -> None:
    buffer, total = buffer_type(4096), 200_000

    def receive() -> None:
        done = 0
        while done < total:
            room = buffer.capacity - buffer.available
            done += buffer.write(_numbers(min(128, room, total - done), done))

    writer = threading.Thread(target=receive)
    writer.start()
    done = 0
    while done < total:
        count = min(512, total - done)
        block = buffer.peek(count)
        if block is not None:
            np.testing.assert_array_equal(block, _numbers(count, done))
            done += buffer.skip(count)
    writer.join()
    assert buffer.lost == 0
