# Third-party notices

PolyglotSpeech is licensed under the MIT licence ([LICENSE](LICENSE)). This file covers code that was
adapted from other projects and is part of this repository. Installed dependencies and downloaded models
and data keep their own licences; the README names those of the models and data.

## Silero VAD

- Source: <https://github.com/snakers4/silero-vad>, version 6.3
- Used in: `src/polyglotspeech/pipeline/silero.py`, which follows the network definition in
  `src/silero_vad/tinygrad_model.py`. The weights are read from the installed `silero-vad` package and are
  not part of this repository.

```text
MIT License

Copyright (c) 2020-present Silero Team

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
