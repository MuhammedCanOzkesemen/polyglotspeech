# Trying the product in GitHub Codespaces: plan

Status: **plan only, nothing is created** (25 December 2026). Creating a codespace needs a separate approval.

**Goal:** speak to the product with a real microphone, in a browser, without running Python on the Windows computer, at no cost, and with an address
that only the owner can open. It is a trial and not a public demo.

## 1. Why Codespaces

| Question | Answer |
|---|---|
| Who can open the page? | [Only the creator of the codespace](https://docs.github.com/en/codespaces/reference/security-in-github-codespaces), after signing in to GitHub. Forwarded ports are private by default |
| What does it cost? | Nothing within the [monthly quota](https://docs.github.com/en/billing/concepts/product-billing/github-codespaces) of a free account: 120 core hours and 15 GB-months. A machine with 4 cores can run for 30 hours |
| What if the quota is used up? | Without a payment method, usage is blocked. **With one, a budget has to prevent charges** (step 1) |
| Does the microphone work? | Browsers allow it on HTTPS pages, and the forwarded address uses HTTPS. To be confirmed in the trial |
| How fast is it? | There is no GPU. On a CI machine, 18 s of Turkish took 25 s and 24 s of Polish took 11 s (one recording each) |

## 2. Settings

| Setting | Value | Reason |
|---|---|---|
| Branch | `main` | the product is there since 29 December 2026; before, it was `feat/web-app` (#22) |
| Machine | 4 cores, 16 GB; the size is checked on the page that creates the codespace | same class as the CI machine on which the product ran |
| Image | GitHub's default image, no own container, no prebuild | does not count as storage |
| Models | one language at a time | system B needed 10.1 GB of main memory on Kaggle; both models without a GPU are not measured |
| Address | port 8000, **private**, never public or shared | the product has no login |
| Server | `--host 127.0.0.1`, the default | only the forwarded port reaches it |
| Idle timeout | 15 minutes (default 30) | a forgotten codespace stops using the quota |
| Secrets | none | both models can be downloaded without a token |

## 3. Steps

1. **Owner, before anything else:** open the billing page of the GitHub account. If a payment method is stored, set the Codespaces budget to 0 with usage
   stopping at the limit. Read how much of the quota is left.
2. **Owner:** create the codespace from `main` with 4 cores. If only smaller machines are offered or a price is shown, stop.
3. Install the locked packages and the engines with the same commands as the CI job `product`.
4. Start with **Polish** (`--route pl=cohere-transcribe-2`): the faster of the two in CI. First use a public recording, then the microphone.
5. **Owner:** check that port 8000 is marked *Private*, and that its address asks for a login in a private browser window.
6. **Owner:** speak the test cases of section 4. Then the same with Turkish, and with English if there is time.
7. Stop the codespace, and **delete it the same day**. Note the quota that was used.

Expected use: 2 to 3 hours with 4 cores, which is 8 to 12 of the 120 core hours (*estimate*). Downloads are about 3 GB for Turkish and 4 GB for Polish and
English, plus the packages.

## 4. What is tested

| Case | Passes if |
|---|---|
| A normal sentence, 5 to 10 s | text appears; first and last word are there |
| One short word ("tak", "evet", "yes") | text or a clear message, and always the warning for short speech |
| Silence for 5 s | "no speech", no invented text |
| A sentence with a name and a number | noted, and corrected by hand on the page |
| Headset and laptop microphone | both can be used |
| Waiting time | noted; there is no limit on this machine |

These are checks of the product and not a measurement of accuracy: one speaker and a few sentences give no error rate.

## 5. Privacy

The voice is sent to a virtual machine of GitHub, over an encrypted connection, and is processed there in memory. The product stores neither audio nor text.
Only the owner speaks, about nothing personal. Texts are not copied into the repository or into an issue.

## 6. Stop rules

Stop and ask if a price or a payment page appears, if the port cannot be kept private, if more memory is needed than the machine has, or if anything
asks for a token.

## 7. After the trial

- **It works:** merge #21 and #22, and choose a home for the public demo.
- **It is too slow to judge:** the quantised engine for the processor is the next thing to try, not a paid machine.
- A public demo stays a separate decision. Zero-cost options, limits and a login are not decided here.
