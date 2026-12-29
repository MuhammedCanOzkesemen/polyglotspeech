# Review of security, privacy and errors

25 December 2026, of the server and the page; 28 December 2026, of the public demo and the workflows. Read in the code. It is a review by the developer and not a penetration test.

## Repaired

| Found | Consequence | Now |
|---|---|---|
| A visitor who left during a request caused a traceback **with the address of the visitor** in the log | personal data in a log that promises none | nothing is logged for it; other errors only by their type, without an address |
| Every website could reach the server under a name of its own that points to 127.0.0.1 (*DNS rebinding*) | a foreign page could use the model of this computer | only known names are answered, otherwise 421; `--allow-host` for others |
| Four slow senders could keep all places for as long as they liked | nobody else is served | a recording has 120 s to arrive |
| Any number of connections, each one a thread | memory runs out | at most 64 |
| "The server is busy" was sent before the recording was read | the browser showed a broken connection instead of the message | the recording is read and thrown away first |
| Requests that cannot be read were answered by the standard page, which repeats them | no security headers, and the request in the log | the same headers as everywhere, nothing repeated |
| A used port or a missing connection ended in a traceback, the port only after minutes of loading | no hint what to do | one sentence, before the loading |
| `docker stop` would have waited 10 s and then killed the process | | it stops at once |

Added: `Cross-Origin-Opener-Policy` and `Cross-Origin-Resource-Policy`; a warning when the server listens on more than this computer.

## The public demo and the workflows

| Found | Consequence | Now |
|---|---|---|
| Gradio keeps every run in the browser of the visitor | recordings and texts would stay on a shared computer | switched off; a check looks into the browser after a transcription |
| Gradio opens addresses for uploads, files and statistics | foreign files on the disk of the demo | only the seven addresses of a transcription are open, everything else is 404 |
| A question to Gradio has no useful limit of size | memory runs out | refused by its length before it is read |
| ZeroGPU prints errors of the program | an error could contain what was said | the program catches them and prints only their type |
| The actions in the workflows were named by version | whoever takes over an action could change what runs here | pinned to a commit |
| Finished studies ran again on changes | more code from others than needed | started only by hand |

CodeQL reads the Python, the JavaScript and the workflows on every pull request. It has five findings, all in the test tools in `tools/`, none in the product or the demo (29 December 2026). Four are corrected: a phrase from the command line was used as a regular expression, and an answer of Chrome was called without a check that somebody waits for it. The fifth was looked at twice and closed as intended: `check-app.mjs` sends a test recording to the server it was told to test. File and address both come from the command line of the developer. In CI the address is `localhost` and the recording is public.

## Checked, nothing to do

- The recording: size and signature before decoding, at most 60 s are decoded, damaged and compressed files are refused.
- Another website cannot send a recording with its own address: `audio/wav` needs a permission that the server never gives.
- The page writes texts only as text, never as HTML; the policy allows no foreign scripts.
- Models are pinned to a commit, loaded without remote code; packages are locked and checked for known vulnerabilities in CI.
- Logs contain neither texts nor recordings (tests, and a check with a real model).

## Open, and why

| | |
|---|---|
| Anybody can use the public demo | wanted. Hugging Face provides the encryption and counts the GPU time of each visitor. Two use a GPU at once and four the processor; everybody else waits or is told that the server is busy |
| Another website can send recordings to the public demo | low risk. Gradio answers every origin. The demo has no login and stores nothing, so there is nothing to read; at worst it becomes slow for others |
| **Pillow 13.0.0 in the demo**, CVE-2026-137940 | cannot be reached there; repaired in the next version, expected on 2 January 2027 ([below](#pillow-in-the-demo)) |
| The demo runs on PyTorch 2.13, the product on 2.16 | ZeroGPU offers nothing newer. The job *Public demo* checks its packages for known vulnerabilities |
| Login, encryption, limit for each user | belongs in front of the server and only matters for a public address ([deployment](deployment.md)) |
| A model that hangs keeps its place | not seen so far; a time limit would need a separate process |
| Memory can hold a recording for a while after the answer | Python frees it, but does not overwrite it |

## Pillow in the demo

Judged on 29 December 2026. **Low risk: no reason to keep the demo offline, and no exception in the check.**

| | |
|---|---|
| What it is | [CVE-2026-137940](https://github.com/python-pillow/Pillow/security/advisories/GHSA-rr9w-vmjp-9cg9): dividing a prepared image by -1 with `ImageMath` ends the program. It cannot read or change data |
| Why it is there | Gradio needs Pillow. The product has no Pillow |
| Can a visitor reach it? | **No way was found.** Somebody would have to give the demo an image *and* the demo would have to calculate with `ImageMath`. The demo takes only sound, and the address for uploads is closed ([test](../tests/test_demo.py)). The Python code of Gradio 6.34.0, its client, spaces 0.53.0, transformers 5.27.1, huggingface-hub 2.8.0 and silero-vad 6.3 does not contain the word `ImageMath` |
| Worst case, if this is wrong | the demo stops and is started again. Nothing is stored that could be lost |
| Repair | [merged](https://github.com/python-pillow/Pillow/pull/10641) and planned for Pillow 13.1.0, whose date is 2 January 2027. Gradio 6.34.0 allows it, because it asks for less than 14 |
| What to do then | start *Public demo* again: *packages* has to become green without any change. Then deploy again, or choose *Factory rebuild* in the settings of the Space |

Until then *packages* stays red, so that the finding is not forgotten.
