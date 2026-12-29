# Trial with a native Polish speaker

Planned for 26 December 2026, about 45 minutes. It closes phase 1. **Polish is the reference system; English has the new sound check.** The limits in
section 4 were fixed before the trial. General advice: [voice-trial.md](voice-trial.md).

## 1. Before the speaker arrives

- [ ] GitHub billing page: how much of the free Codespaces quota is left, and a budget of 0 if a payment method is stored
- [ ] Codespace from the branch `feat/speech-check`, 4 cores and 16 GB. Stop if a price is shown
- [ ] One command for both languages, about 10 minutes the first time:

```bash
bash scripts/trial.sh --sound-check en pl
```

- [ ] Port 8000 is *Private*; one test sentence works
- [ ] A headset and the microphone of the laptop, chosen in the settings of the browser

**Consent.** The voice of another person is personal data. Say this first, and start only after a yes: *the recording goes over an encrypted connection to a virtual
machine of GitHub, is processed in memory and is not stored; only counts are written down, without a name; stopping is possible at any time.* No real names, addresses or
account data are spoken.

## 2. Polish, by the native speaker

Read each line once, normally, as to a telephone. **First everything with the headset, then everything with the laptop** at arm's length. Every recording counts, also a bad one.

**A. Twenty single words**

> tak, nie, dobrze, stop, start, dalej, wstecz, koniec, proszę, dziękuję, halo, pomoc, dzisiaj, jutro, zero, jeden, pięć, dziesięć, głośniej, ciszej

**B. Eight commands**

1. Zadzwoń do Anny Kowalskiej.
2. Ustaw budzik na szóstą trzydzieści.
3. Włącz światło w kuchni.
4. Jaka będzie jutro pogoda w Krakowie?
5. Dodaj mleko i chleb do listy zakupów.
6. Wyślij wiadomość do Piotra, że się spóźnię.
7. Zatrzymaj muzykę.
8. Przypomnij mi jutro o wizycie u lekarza.

**C. Four sentences**

1. Jutro o dziewiątej spotkamy się w biurze i omówimy nowy projekt.
2. Anna Kowalska leci siedemnastego marca z Warszawy do Londynu.
3. Wzięliśmy książki z biurka i włożyliśmy je do torby.
4. W Szczebrzeszynie chrząszcz brzmi w trzcinie.

**D. Five sounds:** five seconds of silence, typing, a cough, clearing the throat, laughter

## 3. English, by the owner

With the headset: *yes, no, okay, stop, start, next, back, thanks, hello, help*, then the five sounds of part D. This checks the new sound check.

## 4. Count, and decide

| | Headset | Laptop | Limit, per microphone |
|---|---|---|---|
| A: right words of 20 | | | at least 13 |
| A: wrong words **without** the note "Very short" | | | 0 |
| A: nothing written | | | is counted |
| B: commands that could be carried out, of 8 | | | at least 6 |
| C: first and last word there, of 4 | | | 4 |
| D: sounds with text, of 5 | | | is counted; 0 for silence |
| English: right words of 10 | | | at least 8 |
| English: sounds with text, of 5 | | | at most 1 |
| Longest waiting time | | | is counted |

- Digits, capitals and punctuation do not count as mistakes.
- **Why 13:** on real Polish recordings the reference wrote 99 of 120 short texts correctly. A system of that quality misses the limit in about 2 of 100 trials.
- **All limits met:** phase 1 can be closed, and each merge is proposed for approval.
- **One is missed:** nothing is merged. The words are compared with the recordings by ear at once, because nothing is stored.
- One speaker gives no error rate. The numbers are not published as an accuracy.

## 5. Afterwards

- [ ] Send the filled table, without texts or names
- [ ] Stop the server with Ctrl+C, then **delete the codespace** and note the quota that was used
