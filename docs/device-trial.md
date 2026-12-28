# Trial on an iPhone and a laptop

For the criteria K2 and K3 in [acceptance-v0.1.0.md](acceptance-v0.1.0.md). About 10 minutes for each language and device. It tests the product itself, in a codespace. The public demo runs on other
hardware and is tried separately.

## 1. Prepare

- [ ] Open the [form](../tools/device-trial.html) on the laptop. It works without the internet
- [ ] Open the billing page of GitHub: is there quota left, and is the budget 0 if a payment method is stored?
- [ ] Create a codespace from the branch `release/v0.1.0`, 4 cores and 16 GB. **Stop if a price is shown**
- [ ] Polish and English: `bash scripts/trial.sh --sound-check en pl`. Turkish needs its own start afterwards: end the first with Ctrl+C, then `bash scripts/trial.sh tr`
- [ ] *Ports*: 8000 stays **Private**

## 2. On the iPhone

- [ ] In Safari, sign in to `github.com` with the same account. The private address opens only then
- [ ] Copy the address of port 8000 from the *Ports* tab and open it on the phone. GitHub may show a page of its own first: *Continue*
- [ ] Allow the microphone. If it was refused before: *Settings → Apps → Safari → Microphone*
- [ ] Hold the phone as for a video call. No headset, and turn off silent mode only if you want to hear the recording

**Before a Polish speaker starts,** say it and wait for a yes: *the recording goes over an encrypted connection to a virtual machine of GitHub, is processed in memory and is not stored; only counts are
written down, without a name; stopping is possible at any time.*

## 3. Measure

- [ ] One sentence of your own to try it. It does not count
- [ ] The 10 sentences of the form, each one recording. Press the button, wait until the page says *Recording*, speak, wait a moment, press again
- [ ] Mark wrong words in the form, or paste the text
- [ ] Three recordings of 10 seconds without speaking
- [ ] The other checks of the form: copy, download, file, and on the phone a locked screen and another app
- [ ] The same on the laptop. Write down whether the sound effects of Windows are on. Change nothing in between

## 4. Afterwards

- [ ] *Copy the result* and send it. It contains counts and no text of the speaker
- [ ] Close the page on both devices, stop the codespace and **delete it**
