# The page "Studio"

Since 27 December 2026. The owner approved the design ("v4"); this branch connects it to the product. The reasons behind the behaviour of the page are in
[web-interface-plan.md](web-interface-plan.md). **Not merged:** the trial with a Polish speaker uses the page before it.

## 1. What comes from the design, and what does not

Layout, colours, texts and the wave are those of the design. Without a text on the page, pictures of both are equal pixel by pixel on a computer, a tablet and a phone,
in the dark and the light theme. One thing differs: two percentages in the experiments are now written as the language of the page writes them (16,76%).

| Changed on request | |
|---|---|
| The wave | 15% faster: one breath in 10.0 s instead of 11.5 s |

The design was a preview without a product behind it. These behaviours of the present page were missing and are kept:

| Kept | Without it |
|---|---|
| 0.3 s of sound after the button, and a start only when the microphone is steady | first and last words get lost |
| *Cancel* and *Try again*, also in another language | a slow or busy server costs the recording |
| Notes for a quiet, forbidden, missing, broken or disconnected microphone | "check your permission" for every cause |
| Every warning and error in three languages | English codes such as `too_few_words` on the page |
| Message 10 s before the limit, and a note that the end may be missing | the text just stops |
| The question before a corrected text is lost | a reload deletes it |
| No limit for the answer | the preview gave up after 120 s; without a GPU a long recording can take longer |

New decisions, each with its reason:

- **Consent is asked once, before any sound leaves the page**, and says that sound is not stored. The design asked before every recording, which nobody reads any more after the
  third time. The answer is forgotten when the page is reloaded.
- **While recording, the wave follows the voice on modest devices too**, up to ten times in a second. The design kept it still on every device that reports four cores or fewer,
  so nobody saw there whether the microphone hears. Without a recording it still rests on them, and always for people who prefer less motion.
- **A long text makes its field higher.** The design showed two lines of a sentence of 37 words.
- **The page shows only models and devices that the server names.** A language without a model cannot be chosen.
- **A recording goes on when another window covers the page on a computer.** People read a text from there. On a phone it ends, as in the design.
- **A file with hours of sound is refused before it is decoded.** 30 MB of quiet speech can need more than a gigabyte of memory and close the page of a phone.

## 2. Files: WAV, MP3 and M4A

The browser decodes the file and sends only its sound, as mono WAV. Names, places and pictures inside a file stay on the device. WAV keeps its sampling rate, so the server gets the
values of the file; MP3 and M4A are decoded to 16 kHz, which the models use. The server checks size, length and format again, as before: 25 MB and 60 s.
At most 30 MB and 59 s, one file at a time.

## 3. The wave costs little

It is painted once per size and theme; after that the browser only scales the finished picture. It rests while the page scrolls or is not visible, for people who prefer less motion,
and on modest devices (four cores or 4 GB of memory at most, or a wish to save data) until somebody starts it.

Measured in Chrome with the processor slowed down six times, as a stand-in for a phone. One run each, so small differences mean nothing:

| | Design | This page |
|---|---:|---:|
| Processor at rest | 8.5% | 9.1% |
| Processor while recording | 42.0% | 43.6% |
| Time between two pictures while scrolling, median | 16.6 ms | 16.7 ms |
| The same, slowest 5% | 18.5 ms | 17.7 ms |

With four cores, the wave rests in both until a recording starts: 0.5% and 0.6% at rest, 28.3% and 31.3% while recording.
The 3 points are the price of a wave that shows the voice on these devices.

## 4. What was tested

| | How | Result |
|---|---|---|
| Real models | Chrome on a computer without a GPU, on every change (`pipeline-smoke.yml`): one recording for each language, from the microphone, as WAV, MP3 and M4A, and sent without the page | the same text in all five ways |
| Chrome | prepared answers: whole path, limit, files, microphones, busy and slow servers, three languages (`tools/check-app.mjs`) | passed |
| Firefox 162 | prepared answers, microphone and files (`tools/check-browsers.mjs`) | passed |
| Safari 27.2 on a Mac | prepared answers, files (`tools/check-browsers.mjs`) | passed |
| The public demo in a frame of another site | Safari on a Mac and Firefox, a prepared answer to a file (`tools/check-demo-frame.mjs`) | passed |
| Safari on a simulated iPhone 16 Pro, iOS 26.2 | the same, **once by hand** on 27 December 2026 | passed. Not repeated on every change: in the other tries its Safari did not start, so the page was never opened |

One recording for each language shows that the parts work together. It says nothing about accuracy, which is measured in [robustness-result.md](robustness-result.md).

Not tested, and to be said openly:

- **Phones only by hand.** The owner used the demo with the microphone of a real iPhone in Safari on 29 December 2026, in all three languages ([results](public-demo.md#without-free-time-the-processor)). Accuracy on a phone is not measured, and Android was only simulated in Chrome.
- **No voice in the automatic test of Safari.** Its driver has no microphone.
- **The wave in Safari on a Mac, as it is painted for users.** The test machine does not show anything that a page paints with the graphics card, not even a plain rectangle.
  Painted by the processor instead, the wave was right there, and on the simulated iPhone it was right without any change.
- **Nobody who speaks Polish has read the Polish texts.**
- A phone cannot use the microphone at all over plain HTTP: browsers allow it only on the computer itself or with HTTPS, and the server has no HTTPS on purpose.
