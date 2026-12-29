# Review of security, privacy and errors

25 December 2026, of the server and the page. Read in the code; every repair has a test. It is a review by the developer and not a penetration test.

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

## Checked, nothing to do

- The recording: size and signature before decoding, at most 60 s are decoded, damaged and compressed files are refused.
- Another website cannot send a recording with its own address: `audio/wav` needs a permission that the server never gives.
- The page writes texts only as text, never as HTML; the policy allows no foreign scripts.
- Models are pinned to a commit, loaded without remote code; packages are locked and checked for known vulnerabilities in CI.
- Logs contain neither texts nor recordings (tests, and a check with a real model).

## Open, and why

| | |
|---|---|
| Login, encryption, limit for each user | belongs in front of the server and only matters for a public address ([deployment](deployment.md)) |
| A model that hangs keeps its place | not seen so far; a time limit would need a separate process |
| Memory can hold a recording for a while after the answer | Python frees it, but does not overwrite it |
