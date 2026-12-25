# The page: assessment and plan

Status: **plan and draft. The product is not changed**, and nothing is merged before the trial with a Polish speaker. The draft is [web/mockup.html](web/mockup.html): open it in a browser; it has invented content and records nothing.

## 1. Assessment of the present page

Read in the code, and used at 1280 and 375 pixels, dark and light.

**Good, and kept:** one clear action; honest notes instead of a confidence number; the text can be corrected and compared with the recording; status is announced to screen readers; works on a phone; no foreign scripts, fonts or cookies; strict security headers; no build step.

| # | Problem | Consequence | Weight |
|---|---|---|---|
| 1 | "Start speaking" empties the text at once, also a corrected one | **work is lost without a question** | high |
| 2 | Recording ends after 59 s without a clock, a warning or a message | the user keeps talking and does not know it | high |
| 3 | During "Transcribing…" nothing shows how long it takes, and it cannot be stopped | without a GPU this looks like a broken page | high |
| 4 | Everything is in English | a Polish speaker has to read "Some words may be missing" in a foreign language | high for Polish |
| 5 | A thin empty bar stands on the page before anybody speaks | looks like loading or a divider | medium |
| 6 | A very quiet microphone is noticed only after the answer | one useless attempt | medium |
| 7 | Nothing shows which model answered, or where the time went, although the pipeline measures every stage | **a reviewer sees a text box and not the engineering** | high for the portfolio |
| 8 | Without a microphone the page cannot be tried | a recruiter closes it | high for the portfolio |

## 2. What the page should be

A calm tool for one task. The engineering is one click away and never in the way.

| Part | Decision |
|---|---|
| Language | three visible buttons instead of a list, in their own language (*Polski, English, Türkçe*) |
| Recording | the button, a clock with the limit, and the real sound as bars. A message in the last 10 s |
| Result | the text is the largest element. Notes stand directly above it |
| Earlier texts | stay on the page until it is closed, in memory only. Problem 1 disappears without a question to the user |
| How this text was made | closed by default: model, speech found, time of every stage. All of it is measured already |
| Colours and type | one green for actions, red only for "Stop", yellow only for notes. System fonts, no download. Contrast of text at least 4.5, of edges at least 3 |
| **Not planned** | accounts, stored history, a framework, animations, live text (not confirmed yet), marks for names (not measured yet) |

## 3. Steps

Each step is one pull request that can be used alone. Tests run in a real Chrome in CI, as today.

| Step | Content | Done when | Effort |
|---|---|---|---|
| **1. Nothing is lost** | earlier texts, clock, message at the limit, "Stop waiting" | a corrected text survives a new recording; the message at 59 s is tested; stopping gives the button back at once | small |
| **2. Polish and English page** | all texts in one table per language; the page follows the browser and can be changed | no text is missing in a language (test); **a native speaker has read the Polish texts** | small |
| **3. The new look** | the draft, with bars and the note for a quiet microphone | 375 to 1280 pixels without sideways scrolling, keyboard only, contrast checked | medium |
| **4. For reviewers** | "How this text was made"; three example recordings under a free licence; a page with the measured results and their limits | a visitor without a microphone sees a Polish result in two clicks | medium |

Order: 1, 2, 3, 4. Step 4 matters most for an application, but it should show a page that is already right. Turkish texts follow after Polish and English.

**Technical limits:** plain HTML, CSS and JavaScript as today, about 300 lines more. Step 4 adds the name of the model and the times to the answer of `api/transcribe`; the confidence stays out on purpose. "Stop waiting" ends the waiting of the page, not the work of the model: that would need a change of the server and is left out. Everything still stays in memory.

## 4. What the trial can answer first

These questions cost one minute at the end of the trial and change nothing in it:

1. Was it clear when to speak and when it was finished?
2. Did you read the note above the text?
3. Which words of the page would you say differently in Polish?

If the speaker is confused at another place, that problem goes to the front of the list.

## 5. Hosting

A public address is a separate decision of the owner. The page needs a GPU to be fast, and a free one is shared and sleeps. For the application, a short screen recording and the examples of step 4 are safer than a live server that is asleep when somebody looks.
