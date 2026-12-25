# Our own C++ module: where it is worth it

Status: **proposal, nothing is built.** Written on 25 December 2026. It replaces section 5 of [contributions-plan.md](contributions-plan.md) for phase 2.

**Recommendation:** a small C++ library for the sound *before* the model: ring buffer, change of the sampling rate and log-mel features for live audio, used from Python
through pybind11. A second module, a decoder that prefers given names, follows only if the measurement shows a reason.

## 1. Where Python really is the problem

| Part of live recognition | Is C++ worth it? |
|---|---|
| Neural network | **No.** Libraries do this in C++ already. Own kernels would be slower and prove little |
| **Sound before the model** | **Yes.** `resample()` in `pipeline/audio.py` works on complete recordings only, its description says so. Live audio at 44.1 or 48 kHz needs a filter that remembers the last block. The feature extractor in `transformers` keeps no state either: each block has to repeat the overlap |
| Handing sound from one thread to another | **Yes, as part of it.** The thread that receives sound must never wait for the model |
| Text search of the streaming model | **Perhaps.** It runs one step per token in Python. The share of the time is unknown and is measured first |
| Voice detection, WER | No. Silero and RapidFuzz are native already |

**What we must not promise:** the network will take most of the time, so this module hardly shortens the total. Its benefits are correct sound across blocks, few and
short outliers while the model keeps the processor busy, and a front end that a phone could use as well. If the numbers show no benefit, that is the published result.

## 2. The module

```text
browser, 48 kHz blocks -> ring buffer -> resampler to 16 kHz -> log-mel -> streaming model (Python)
        receiving thread |<-------- C++, without the Python lock -------->|
```

| Part | Design |
|---|---|
| Ring buffer | fixed size, one writer and one reader, atomic positions, no lock. If it is full, lost samples are **counted and reported**, never dropped silently |
| Resampler | polyphase low-pass filter, 44.1 or 48 kHz to 16 kHz, keeps its state between blocks |
| Features | pre-emphasis, windows of 512 samples every 10 ms, mel filters; the FFT comes from a small library with a permissive licence |
| Python side | pybind11, NumPy arrays without copies where possible, the Python lock is released during the work |
| Size | about 500 lines and tests (*estimate*) |

- **Own package** in `native/`, built with scikit-build-core. The product keeps a Python version of the same interface and runs without a compiler.
- **Built and tested only in GitHub Actions and on Kaggle, on Linux.** Nothing native runs on the Windows computer.
- pybind11 (BSD) rather than nanobind: nanobind makes smaller files, but pybind11 is better known, and this interface has three classes.

## 3. A fair comparison

| Version | Why |
|---|---|
| Python as `transformers` does it | the present way |
| Python with NumPy, written carefully | otherwise we compare C++ with slow Python |
| [kaldi-native-fbank](https://pypi.org/project/kaldi-native-fbank/) (Apache 2.0) | an established C++ library; if it is as good, our features are not needed |
| **Ours** | |

- **Correct first:** features equal to those of `transformers` within 1e-4, cut into random blocks and in one piece; the same text on the same recordings.
- **Then fast:** time per block as median, 99th percentile and maximum, alone and while a model runs in parallel; memory; real-time factor of the whole chain.
- **Safe:** address, undefined-behaviour and **thread** sanitizers in CI, and one hour of audio without growing memory.

**It enters the product if** the text is identical and the 99th percentile under load is at most half of the better Python version. Otherwise it stays a documented comparison.

## 4. The second candidate: names that the recogniser should know

An assistant has to write "Zadzwoń do Anny Kowalskiej" with the name from the contacts. A streaming transducer can prefer such names while it searches:
a search tree of word pieces ([method](https://arxiv.org/abs/2409.13514)) raises the score of matching texts. This has **more value for the user** than faster features and fits the
names and inflection of Polish, but it is harder.

- It starts in Python, to see whether names improve without wrong insertions.
- C++ follows if it helps **and** the search takes at least a fifth of the time of a block.
- sherpa-onnx has such a function. It is the baseline to beat, or the solution to use.

## 5. Alternatives considered

| Alternative | Assessment |
|---|---|
| Our own program around whisper.cpp or sherpa-onnx | quick, but shows integration and little of our own |
| Own inference engine | weeks, slower than the existing ones |
| Rust | good tool, not in the advertisement |
| Resampling in the browser | simple: a page can ask for 16 kHz. **To be tested first**, because it can make our resampler unnecessary for the page. Files and other clients still need one |

## 6. Effort and order

| Step | Effort (*estimate*) | When |
|---|---|---|
| Time per stage in Python | part of the streaming measurement | first |
| Ring buffer and resampler, with sanitizers | 2 to 3 h | after the measurement |
| Features, bindings, comparison | 3 to 4 h | while a training run waits for Kaggle |
| Names in the search | 4 to 6 h | only if section 4 says so |

Main risks: code that nobody can explain in an interview, so the owner reviews each part before the next; and a second build, which is why the product works without it.
