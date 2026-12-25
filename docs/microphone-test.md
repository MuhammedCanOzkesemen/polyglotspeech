# Microphone test with our own voice (C2)

Status: first test recordings with a headset and a laptop, **nothing uploaded, nothing transcribed**. The phone is not used for now, so its steps are optional. Decisions and privacy rules:
[robustness-plan.md, section 3](robustness-plan.md#3-c2-pilot-with-our-own-recordings).

**Question:** what goes wrong with a real microphone that public data does not show? One speaker says nothing about other people, so the
result is a list of failures. It never ranks the models.

## 1. Before recording

- Create an empty folder **outside the repository** and outside folders that a cloud service copies, such as OneDrive.
- Connect the headset. Then start [tools/start-recorder.ps1](../tools/start-recorder.ps1) in PowerShell, from the folder of the repository:
  `powershell -NoProfile -File tools\start-recorder.ps1`. If Windows refuses it, do not change the execution policy; one microphone works without it. It opens
  [the recorder](../tools/recorder.html) at `http://localhost:8765/`, only for this computer. Use Chrome or Edge, and allow the microphone *while visiting
  the site*.
- The page blocks every connection to the internet and writes only to the folder that you choose.
- Use the room as it is. With a phone: put it next to the laptop.
- Everybody else leaves the room: a voice in the background is personal data too.

## 2. Recording, about 25 minutes per language (*estimated*)

1. Choose the folder, allow the microphones, and choose the **headset** and the **laptop**. They record at the same time. With only one microphone,
   choose *(none)* for the other. Speak a test sentence and look at the levels: the headset is normally louder.
2. Choose the language and press *Begin*. With a phone: start its recording app before, and let it run without a break.
3. Follow the page: 20 sentences, 20 short answers, 10 quiet sentences, 6 times free speech of up to 29 seconds, 3 times the silent room. Space starts and
   stops, Enter goes on. Leave about half a second before and after you speak.
4. For free speech, write down **exactly** what you said, before any model has seen it.
5. Press *Setup*. With a phone: stop it only then. One phone file belongs to one *Begin*. After a break, start a new one.
6. Record the 20 sentences again with *processed by the browser*. For the laptop, choose *(none)* as the headset. This shows what noise suppression, echo cancellation and gain control change.
7. Only with a phone: copy the phone file to the laptop by cable, choose *Add a file that the phone recorded*, and select it. The page finds the recordings in it by their
   loudness and cuts them. If it finds no match, it says so and saves nothing.

**One microphone also works without the starter**, by opening `recorder.html` directly. Chrome does not remember the permission of a page that was opened
as a file, and then hides the names of all microphones. The page can open only the standard microphone of Windows in that case.

The silent room is recorded only with the first language. The page continues where it stopped, also on another day.

| Compared | Tells |
|---|---|
| headset and laptop, same moment | what the device changes, since the speech is identical |
| headset with and without processing | what the browser changes; the sentences are spoken twice, so small differences mean nothing |
| no voice detection, trimming as in C1, equal loudness, gate | whether [the cause found in C1](voice-detection.md) also appears with a real microphone |

### Check the sound first

Choose the folder and press *Check the sound quality of the folder*. The report is made in the browser, contains no text, and does not need the microphones.

| Value | Meaning | Look closer if |
|---|---|---|
| distance | how far speech is above the noise of the room | below 10 dB; from 20 dB on it is good |
| high tones | the same above 5.5 kHz | below 6 dB: the voice sounds like a phone call, for example with a Bluetooth headset |
| samples too loud | the voice was cut off at the top | more than a few |
| exact silence | the microphone delivered only zeros: a driver that removes noise, or a dropout | the report says SPEECH LOST: the other microphone heard speech at that moment |

The limits are rules of thumb. Each value is the median of the recordings of one microphone. The distance is measured against the
short pauses before and after you speak.

A noise below -80 dBFS means that Windows, the driver or the headset removes the noise. The distance then says little about the room. Leave this switched on:
people who try the product have it too.

## 3. Approval before the upload

The models do not run on the Windows computer, so they can hear the recordings only on a platform such as Kaggle. **Nothing is uploaded before the
speaker agrees at that moment** to all of these points:

- [ ] Platform: Kaggle, a private dataset and a private notebook
- [ ] Files: only the folder of the recorder, looked through before, without the original files of the phone
- [ ] Content: no real names, addresses or account data
- [ ] Date of deletion

**Two steps keep this small.** First only the two recordings of one sentence, to see that the whole chain works. Then one language. One sentence says nothing
about accuracy.

## 4. Measurement

Run [notebooks/microphone_test.ipynb](../notebooks/microphone_test.ipynb) as described in its first cell. It writes two files:

- `microphone-numbers.json`: levels, counts and WER per language, kind and device. No text, no name. It may be published after a look at it.
- `private/texts.jsonl`: what was said and what the models wrote. It stays with the speaker, who finds the causes of the failures in it.

`same_moment` in the numbers counts, for every sentence that both microphones heard, whether both, one or none of them led to a wrong text. This is the best
comparison of the microphones, because the speech is identical.

"4" and "four" count as different words. The numbers therefore also contain the errors in recordings without digits.

### First trial: two sentences in Turkish

It answers one question: **does the whole chain work with real recordings?** Only the models of the recorded languages are loaded, here Bitig.

The same chain runs in GitHub Actions with two public recordings and the real model (`scripts/smoke_microphone.py`), so a mistake is found before any voice is
uploaded. [C1b](voice-detection.md#5-result-of-c1b) proposes the mode *gate*, so that is the one to read first; the other three are for comparison. All recordings here are longer than a
second, so the known weakness of the gate with very short answers does not appear in this trial.

Run the notebook with *Run All*, without *Save Version* and without persistence, so that Kaggle stores no output with the texts. Upload only the four recordings and
`session.json`.

| Expected | |
|---|---|
| Recordings and transcripts | 4 and 16 (without voice detection, and its three modes) |
| Pairs | 2 for every mode |
| Good sign | the four modes give the same text, and headset and laptop agree |
| Look closer | an empty text, a lost first word, or a mode that loses words only with the laptop |

The WER of two sentences is not a result: one wrong word already changes it by several points. It is not published.

## 5. Afterwards

- [ ] Both files are downloaded
- [ ] Dataset deleted on Kaggle, and its page is gone
- [ ] Session stopped, and the notebook deleted with all versions, because their output contains the texts
- [ ] Recordings on the laptop and phone kept or deleted, as the speaker decides

Git ignores audio and `session.json`, and [the check before every push](../scripts/check-secrets.sh) refuses them.
