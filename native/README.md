# Live sound before the speech model, in C++

Status: **finished engineering experiment, kept for reference and not used by the product** (decided on 25 December 2026). Nothing is added to it for now. The reasons for this place, the alternatives and the rule for using it are in the plan of phase 2 (`docs/native-audio-plan.md`,
pull request #28).

```text
browser, 48 kHz blocks -> [1] RingBuffer -> [2] Resampler to 16 kHz -> [3] LogMel -> streaming model (Python)
        receiving thread  |                    recognising thread
```

| Part | State | What it has to do |
|---|---|---|
| 1. `RingBuffer` | **built** | hand sound from one thread to another without waiting; count what does not fit |
| 2. `Resampler` | designed, on hold | 44.1 or 48 kHz to 16 kHz with a polyphase low-pass filter that keeps its state between blocks |
| 3. `LogMel` | designed, on hold | pre-emphasis 0.97, Hann window of 400 samples, FFT of 512, 128 mel bands every 160 samples, as Nemotron expects |

## First result: C++ is not needed for this part alone

One block of a microphone (128 samples) every 2.7 ms, four cores, median of three runs, in microseconds ([all values](../results/ring-buffer/report.json)):

| | Python | C++ |
|---|---:|---:|
| Hand over a block, median | 2.9 | 1.5 |
| The same while matrices and Python code run in other threads, median | 3.2 | 1.4 |
| The same, 99.9% of the calls are faster than | 14.9 | 12.8 |
| From the moment the block was due, busy, 99% | 8,101 | 8,670 |

- C++ is twice as fast, but 1.5 of 2,667 microseconds decide nothing. Neither version lost a sample.
- **The wait is caused by other Python threads and is the same for both.** It disappears only if the thread that receives the sound never needs Python. In our web page the sound arrives through Python in any case.
- So the buffer is the proof that build, binding, sanitizers and shared tests work. **The measurement of live text gives the answer for part 3: features take 0.3% of the time** (pull request #29). Speed is no reason to write parts 2 and 3. They stay a design.
- Work that Python really cannot do fast enough is a search that follows several sentences at once and prefers given names. That is the better use of C++ here. It is evaluated in Python first; C++ follows only if the idea works and Python is too slow for it (entity plan, pull request #32).

## Rules

- **The Python class defines the behaviour.** Every part has a version in `pipeline/live_audio.py`, and both pass the same tests (`tests/test_live_audio.py`). The product runs without a compiler.
- **Header only, no dependency** apart from pybind11 for the binding. Part 3 will need an FFT with a permissive licence.
- **Nothing is hidden:** full buffers are counted, wrong input raises an error.
- **The Python lock** is released only for work that is longer than the wait to get it back. The benchmark decides, not a rule of thumb.
- **Built only on Linux**, in GitHub Actions and on Kaggle.

## Interfaces of the next parts

```cpp
class Resampler {                       // one per recording
 public:
  Resampler(int source_rate, int target_rate);
  void process(std::span<const float> sound, std::vector<float>& out);  // appends what is ready
  void finish(std::vector<float>& out);                                 // the end of the filter
};

class LogMel {
 public:
  void process(std::span<const float> sound, std::vector<float>& frames);  // 128 values per frame
};
```

| Test that has to pass first | Limit |
|---|---|
| Resampler: random blocks give the same samples as one piece | equal within 1e-6 |
| Resampler: a tone of 1 kHz stays, a tone of 10 kHz disappears | at most 0.1 dB, at least 60 dB |
| LogMel: features of `transformers` for the same sound | equal within 1e-4 |
| Text of the streaming model on 50 recordings | identical |

## Build and test

```bash
cmake -S native -B build/native -DPOLYGLOT_TESTS=ON -DPOLYGLOT_SANITIZE=thread
cmake --build build/native && ctest --test-dir build/native --output-on-failure
uv pip install ./native && uv run --no-sync pytest tests/test_live_audio.py --no-cov
uv run --no-sync python native/benchmarks/ring_buffer.py report.json
```

CI does the same with the address, undefined-behaviour and thread sanitizers ([native.yml](../.github/workflows/native.yml)).
