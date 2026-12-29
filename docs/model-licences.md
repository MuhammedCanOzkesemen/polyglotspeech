# Licences of the models

Read on 25 December 2026 on the pages of the authors. This is our reading and no legal advice. The repository contains no model files; they are downloaded from the pinned source.

| Model | Used for | Licence | Open question |
|---|---|---|---|
| [Cohere Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) | Polish and English | Apache 2.0 | none |
| [Bitig Large 1.0](https://huggingface.co/turkish-sa-asr/bitig-large-v1.0) | Turkish | Apache 2.0, with a NOTICE file | none |
| [Silero VAD](https://github.com/snakers4/silero-vad) | finds speech | MIT | none |
| [CED base](https://huggingface.co/mispeech/ced-base) | optional sound check in English | Apache 2.0 | **answered below** |
| [Seda 0.2](https://huggingface.co/atasoglu/seda-v0.2) | optional Turkish hybrid | CC BY-SA 4.0 | a changed copy that we publish has to keep the licence. One reason why the hybrid stays optional |
| [Nemotron 3.5 ASR Streaming](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) | proposed for phase 2 | OpenMDW 1.1 | the licence and notices are passed on with the weights, also with our fine-tuned ones |

## CED: files without a licence

We load CED from a [conversion of k2-fsa](https://huggingface.co/k2-fsa/sherpa-onnx-ced-base-audio-tagging-2024-04-19), whose page names no licence. The author publishes the original weights as
Apache 2.0. [weights_source.py](../scripts/weights_source.py) compares every tensor in CI:

- **75 of 76 tensors of the 32-bit file are equal, value by value** (99.94% of all values).
- The last one is the table of positions. The author's own program stretches it when a longer sound is allowed.
- The 8-bit file that we use is the same model: 27 tensors are equal and 49 are equal after rounding.

So the file is a changed form of the Apache 2.0 weights, which that licence allows. Whoever ships the file has to add the licence and say that it was changed. The program of the original project
is GPL 3.0; we neither use nor ship it. If a company wants a named licence on the file itself, the author's page has its own ONNX file, which needs another way of loading.

## Rule for new models

A licence on the page of the author, no limit on commercial use in the default product, and a pinned commit. The ready-made ONNX files of Nemotron name no licence, so phase 2 uses the files of NVIDIA.
