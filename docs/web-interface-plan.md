# The page: what was wrong, what is built, what is left

Status: **steps 1 to 3 are built and tested**. The page has a new design since 27 December 2026: [web-studio.md](web-studio.md) describes the present one, and this file the reasons. Not merged: the trial with a Polish speaker uses the page before this change, and the owner decides afterwards.

## 1. Problems of the page before, and the answer

| Problem | Now |
|---|---|
| "Start speaking" emptied the text at once, also a corrected one | A new recording never touches a text. The one before moves to *Earlier texts*, with its corrections and its recording. The browser asks before the page is closed only if a correction was neither copied nor downloaded |
| Recording ended after 59 s without a clock or a message | A clock with the limit, a message 10 s before the end, and a note at the text that its end may be missing |
| "Transcribing…" could not be stopped and showed no progress | Seconds so far, and *Stop waiting*. The recording stays and can be sent again |
| A busy or failed server cost the recording | *Try again with this recording* |
| Everything was in English | Polish, English and Turkish, also every warning and error. The page follows the browser and remembers a choice |
| A quiet or missing microphone was noticed only after the answer | The level is drawn while speaking; a message after 3 s of almost nothing; separate messages for a forbidden, missing, broken and disconnected microphone |
| Nothing showed how a text was made | Model, speech found and the time of every stage, closed by default |
| No way to keep a text except by copying it | Download as a text file |

Unchanged on purpose: plain HTML, CSS and JavaScript without a framework or a build step; no foreign scripts, fonts or cookies; the strict security headers; nothing is stored on the server; no confidence number.

**What the browser keeps:** the chosen language of the page, in its local storage. Texts and recordings are only in the memory of the page. Of earlier texts, the last nine keep their recording.

## 2. How it is tested

[tools/check-app.mjs](../tools/check-app.mjs) uses the page in a real Chrome, in CI on every change of the page:

- **with prepared answers:** the three languages, a correction that survives silence, a busy server and a new text, trying again, *Stop waiting*, the download, deleting, the message before and at the limit, forbidden, missing and silent microphones, no sideways scrolling at 320, 375 and 1280 pixels in any language, and the contrast of every pair of colours in the light and the dark design;
- **with the real product:** Chrome's microphone plays a public Polish and a public Turkish recording, and a real model writes the text.

The [tests of the server](../tests/test_server.py) check that every warning and every error has a sentence in three languages.

**Not tested:** Firefox, Safari and real phones; a screen reader with a person; whether a native speaker finds the Polish sentences natural.

## 3. Left to do

| | Why it is not done |
|---|---|
| A native speaker reads the Polish texts | needs a person; one minute after the trial is enough |
| Example recordings for a visitor without a microphone | needs recordings with a licence that allows showing them, and their check |
| *Stop waiting* also stops the model | the model cannot be interrupted safely; the server finishes and forgets the answer |
| Live text while speaking | confirmed for Polish on a GPU, in [its own pull request](https://github.com/MuhammedCanOzkesemen/polyglotspeech/pull/42) |

Three questions for the end of the trial: Was it clear when to speak and when it was finished? Did you read the note above the text? Which words of the page would you say differently in Polish?

## 4. A public address

This is a separate decision of the owner. The page needs a GPU to be fast, and a free one is shared and sleeps. For the application, a short screen recording is safer than a live server that is asleep when somebody looks.
