# The public demo

The page and the models of the product on a free GPU of Hugging Face (*ZeroGPU*). Prepared and tested, **not published**: that needs the approval of the owner.

## 1. Why ZeroGPU

Read in the [documentation](https://huggingface.co/docs/hub/spaces-zerogpu) and the [prices](https://huggingface.co/pricing) on 28 December 2026.

| | **ZeroGPU** | Docker, free processor | Docker, small GPU (T4) |
|---|---|---|---|
| Price | none | none | $0.40 an hour, about $288 a month without a pause |
| Who can create it | PRO, or a free account older than 30 days | PRO only | PRO only, and pays for the hours |
| Hardware | half an RTX Pro 6000, 48 GB | 2 processors, 16 GB | T4 with 16 GB, 15 GB of memory |
| Languages at once | **three** (8.3 GB) | Polish and English **or** Turkish | three |
| A sentence | a few seconds with waiting for the GPU, to be measured | slow: 2 to 4 s in Polish with *four* processors, 9 to 21 s in Turkish | 0.7 to 0.9 s |
| Our container | cannot be used: Gradio only | almost unchanged | needs CUDA |
| Limit of a visitor | GPU time each day: 2 minutes without an account, 5 with one | none | none |

## 2. How the page stays the same

Gradio has a mode that only carries requests and leaves the page to the program. The demo uses the files of the product and replaces one of them, `connection.js`. Models, speech detection and checks are the same code.

Two things differ, and are said openly:

- **Turkish** runs in Transformers and not in CTranslate2. Both have a WER of 5.90% on FLEURS validation.
- **PyTorch 2.13** and not 2.16: the newest version in the list of ZeroGPU. The [check](../.github/workflows/demo.yml) transcribes with exactly these versions.

## 3. What is closed

- Gradio stores by default **every recording and text in the browser of the visitor**. This is switched off, and a check looks into the browser after a transcription.
- Only the seven addresses that a transcription needs are open. Uploading files, reading files and statistics are refused.
- The page asks before the first recording is sent, and says that it goes to Hugging Face. [Privacy](privacy.md)
- Errors are logged by their type, never with a text.

## 4. Publishing it

Owner, about 15 minutes, after the approval:

1. `bash scripts/build_demo.sh FOLDER COMMIT` collects nine files. The job *Public demo* does the same.
2. On Hugging Face: *New Space*, name `polyglotspeech`, SDK *Gradio*, hardware *ZeroGPU*, **private** first.
3. *Files → Upload files*: the nine files. The first start installs packages and downloads 7.4 GB.
4. Try each language with one sentence. Then make it public.

To take it offline: *Settings → Pause*, or set it to private.

**Not checked before the first start there:** the GPU itself, the time of an answer, and the counting of the free time. GitHub has no ZeroGPU.
