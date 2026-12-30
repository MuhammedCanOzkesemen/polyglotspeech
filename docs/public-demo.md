# The public demo

The page and the models of the product on a free GPU of Hugging Face (*ZeroGPU*): **<https://muhammedozkesemen-polyglotspeech.hf.space>**

The owner made it public on 29 December 2026, as a **preview**. It is not version 0.1.0, because two of its [criteria](acceptance-v0.1.0.md#state) are not measured yet.

**Share this address and not the page on huggingface.co.** There, a box of Hugging Face covers the language of the page, the theme and the link to GitHub at the top right (seen in a window 1,211 pixels wide).

## 1. Why ZeroGPU

Read in the [documentation](https://huggingface.co/docs/hub/spaces-zerogpu) and the [prices](https://huggingface.co/pricing) on 28 December 2026.

| | **ZeroGPU** | Docker, free processor | Docker, small GPU (T4) |
|---|---|---|---|
| Price | none | none | $0.40 an hour, about $288 a month without a pause |
| Who can create it | PRO, or a free account older than 30 days | PRO only | PRO only, and pays for the hours |
| Hardware | half an RTX Pro 6000, 48 GB | 2 processors, 16 GB | T4 with 16 GB, 15 GB of memory |
| Languages at once | **three** (8.3 GB) | Polish and English **or** Turkish | three |
| A sentence | about 4 s with the way and the queue ([three recordings](#4-the-first-start-on-zerogpu)) | slow: 2 to 4 s in Polish with *four* processors, 9 to 21 s in Turkish | 0.7 to 0.9 s |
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
- The page asks before the first recording is sent, and says that it goes to Hugging Face. [Privacy](privacy.md). Its link leads to the text of exactly the version that runs
- Errors are logged by their type, never with a text.

## 4. The first start on ZeroGPU

29 December 2026, in a **private** Space, commit `67c1f80`. Tried and reported by the owner. **A test that it works, and no measurement of accuracy:** one recording for each language. It does not count for K2.

| | Words right | Response time |
|---|---:|---:|
| Turkish | 7 of 7 | 3.88 s |
| English | 11 of 11 | 4.13 s |
| Polish: *Dzisiaj jest bardzo ładna pogoda i idę na spacer.* | 9 of 9 | 4.14 s |
| 6 s of silence | no text | |

- The Space started, the page looks like the product, and all three languages ran on the GPU.
- The time is what a visitor waits: sending, a place on the GPU, and the model. On a T4 of its own the product needs 0.7 to 0.9 s, so most of it is probably the way and the queue. That was not measured.
- **A real iPhone**, the same day: Safari, the demo in a tab of its own, all three languages with its microphone. Turkish 3.37 s, English 10.21 s, once each.
- **After a few recordings, the free time of the visitor was used up.** See [the free time](#the-free-time-of-a-visitor).
- What happens then has changed since: [the processor answers](#without-free-time-the-processor).

### The free time of a visitor

Read on 29 December 2026 in the [documentation](https://huggingface.co/docs/hub/spaces-zerogpu) and in the source of `spaces` 0.53.0.

- In a tab of its own, the demo gets no account from the page of Hugging Face. The visitor counts as unknown, with **2 minutes of GPU a day**, by the internet address. A PRO account has 40 minutes.
- The time that is really used is counted, and not the 20 s of `GPU_SECONDS`. But that much has to be left, and `spaces` multiplies it by 1.5 on the present GPUs. **Whoever has less than 30 s left is refused, so only about 90 of the 120 s can be used.**
- Moving the models to a new GPU happens after the GPU was given, so it is counted. How long it takes was not known; the demo now writes the times to its log, without what was said.
- People behind one internet address, such as an office, probably share the 2 minutes.

### Without free time: the processor

A recruiter should not need an account, so a visitor without free time is **not** sent away. The GPU stays the first choice. When ZeroGPU gives none, the processor of the same Space answers.

- The Space may use **16 processors and 104 GB** (`cpu.max` and `memory.max`, read by the owner in its log on 29 December 2026). Hugging Face promises neither.
- `demo/spare.py` starts the product itself, as in the container, in a process of its own that only the Space can reach. Same models, same checks; Turkish in CTranslate2, as in the product. It uses up to 12 processors.
- It costs nothing: ZeroGPU has no price, and the hardware of the Space does not change.
- One recording at a time. Others wait, and with more than four the page says that the server is busy. They do not take the two places of visitors with GPU time.
- Whoever stops waiting and asks again waits for the first answer too, because a started one cannot be stopped.
- **Tried in the private Space** by the owner on 29 December 2026, commit `7babd53`, one recording each:

  | | Computed on | Response time |
  |---|---|---:|
  | Polish, iPhone without free time | processor | 2.68 s |
  | English, iPhone without free time | processor | 2.92 s |
  | Turkish, iPhone without free time | processor | 8.70 s |
  | English, computer with a PRO account | ZeroGPU | 6.56 s |

  All four gave a text, and a visitor with GPU time still got the GPU. **How many words were right was not noted, and the length of the recordings neither**, so the times do not say which of the two is faster. It does not count for K2.
- **Not tried:** several visitors at once in the Space. On GitHub, four waited for the processor, and a fifth with GPU time was answered before all of them (`tools/check-demo-queue.mjs`, where the answer of the GPU is a prepared one).
- If the processor cannot answer either, for example in the first minutes after a start, the visitor reads the old message about the free time.
- [demo.yml](../.github/workflows/demo.yml) lets ZeroGPU refuse everything and uses the page like a visitor, with the real models in all three languages.

**The private Space looks broken on an iPhone, and that is no fault of the page.** The owner saw a page without any style on 29 December 2026.
A private Space sends its files only to a browser that shows a cookie, and Safari gives no cookies to a frame of another site. The page itself arrived, and everything else was answered with 404.
Chrome shows the same broken page when these files are missing. A public Space asks for no cookie, and the demo uses none: Safari and Firefox run it in a frame of another site on every change of the demo, with a prepared answer (`tools/check-demo-frame.mjs`).
Nobody has to change a privacy setting.

### After it was made public

29 December 2026, commit `7babd53`, everything without an account:

| Checked | Result |
|---|---|
| Two sentences spoken by the voices of Windows | all words right on the processor, with "nine" written as 9: English in 3.15 s, Polish in 1.77 s. It shows that it works, and no accuracy |
| The page as a visitor uses it (`tools/check-demo.mjs`) | asks before it sends, can stop waiting, and leaves only the language of the page in the browser |
| Files of the Space and its six commits | no token, key or e-mail address; the files are those of the deployment |
| 28 requests that should be refused, and one of 60 MB | 404 and 413. The server behind the demo cannot be reached from outside |
| Chrome in a private window, and Safari | tried by the owner, worked |

**Not tried by hand:** Firefox. It uses the demo on every change, with a prepared answer (`tools/check-demo-frame.mjs`).

## 5. Deployment from GitHub

[deploy-demo.yml](../.github/workflows/deploy-demo.yml) brings `main` to the Space. The owner switched it on once, on 29 December 2026:

| | Where | What |
|---|---|---|
| 1 | GitHub: *Settings → Environments → New environment* | name `huggingface`; *Required reviewers*: the owner; *Deployment branches*: only `main` |
| 2 | Hugging Face: *Settings* of the Space *→ Trusted Publishers* | GitHub Actions, with **all three** claims: `repository` = `MuhammedCanOzkesemen/polyglotspeech`, `branch` = `main`, `workflow` = `deploy-demo.yml` |
| 3 | GitHub: *Settings → Secrets and variables → Actions → Variables* | `HF_SPACE` = owner and name of the Space, as in its address. This switches it on |

- **Order matters:** without step 1, GitHub creates the environment itself, and nobody is asked.
- After a merge that changes the demo or the program, GitHub collects the files, waits for the approval of the owner, uploads them and waits until the Space runs. *Run workflow* does the same by hand.
- **While the Space is private**, the workflow cannot see whether it runs: the token reaches only the files. It ends with a warning, and the owner has to look.
- **No token is stored.** Hugging Face checks which workflow asks and gives it a token for one hour and this one Space ([Trusted Publishers](https://huggingface.co/docs/hub/trusted-publishers)).
- Only files are changed. Visibility and hardware stay as they are.
- **To go back:** revert the merge on `main`. To switch it off: delete the variable.
- 29 December 2026: the first run (`edd7d2a`) uploaded the files, but is red, because the step after it asked for the state of the private Space. The second (`261bd72`) is green. Waiting for a public Space has not been tried.

By hand, without GitHub: `bash scripts/build_demo.sh FOLDER COMMIT` collects ten files for *Files → Upload files*.

To take the demo offline: *Settings → Pause*, or set it to private.
