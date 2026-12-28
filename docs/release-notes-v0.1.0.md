# Release notes of 0.1.0 (draft)

**Not released.** `TO FILL` marks numbers that do not exist yet. The notes are published only if all [criteria](acceptance-v0.1.0.md) are met.

---

## PolyglotSpeech 0.1.0

Speech recognition for Polish, English and Turkish in the browser. Speak for up to 60 seconds or open a WAV, MP3 or M4A file, check the text, correct it, copy or download it.

### How good it is

| Wrong words | Product | Whisper large-v3 | Whisper-small (start of the project) |
|---|---:|---:|---:|
| Polish, FLEURS test | TO FILL | TO FILL | TO FILL |
| English, FLEURS test | TO FILL | TO FILL | TO FILL |
| Turkish, FLEURS test | TO FILL | TO FILL | TO FILL |

| Ten sentences, real microphones | iPhone | Laptop |
|---|---:|---:|
| Polish, native speaker | TO FILL | TO FILL |
| English | TO FILL | TO FILL |
| Turkish | TO FILL | TO FILL |

### What it does

- Nothing is stored: sound and text stay in memory and never reach a log
- A speech detector decides before the model is asked, so that silence stays without text
- Notes on texts that look incomplete, repeated or uncertain
- Page in Polish, English and Turkish, for Chrome, Safari and Firefox

### Known limits

- **Single words are unreliable, above all in Polish.** In two trials with a native speaker 21 of 40 single words were right. **Both trials missed their limits**, on single words and on one of four sentences. This version is made for sentences
- Wrong words are usually not marked. Please check the text
- A cough or another short sound can become a word
- Without a GPU a Polish sentence takes 2 to 4 seconds, and Turkish 9 seconds or more
- No login and no encryption: made for one computer

### Start it

`docker compose up`, then open `http://localhost:8000/`. Needs 16 GB of memory; the first start downloads 4 GB.
