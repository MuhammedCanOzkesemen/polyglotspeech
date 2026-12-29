# The public demo

The page and the models of the product on a free GPU of Hugging Face (*ZeroGPU*). It runs in a private Space and is **not public**: that needs the approval of the owner.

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
- **Not tried yet:** many visitors, the end of the free time, a phone, Safari and Firefox inside the page of Hugging Face.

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
- First run: 29 December 2026, commit `edd7d2a`. The upload worked. The run is red, because the step after it asked for the state of the private Space. Waiting for a public Space has not been tried.

By hand, without GitHub: `bash scripts/build_demo.sh FOLDER COMMIT` collects nine files for *Files → Upload files*.

To take the demo offline: *Settings → Pause*, or set it to private.
