# Phase 2: what to build next, and what not

Status: **order approved on 25 December 2026; no step has been started.** After the Polish trial closes phase 1, only the streaming measurement may begin. Numbers marked *estimate* have not been measured. Every training
run, merge, account or paid service needs its own approval.

**Goal:** evidence for a speech recognition engineer role, first in Polish and English. Turkish is kept as it is.

## 1. What the role asks for

From the [advertisement of Samsung R&D Institute Poland](https://freehire.me/jobs/speech-recognition-engineer-asr-samsung-r-d-institute-poland-xvqcmgn7),
18 December 2026, read on a job portal:

| Asked for | Evidence today | Gap |
|---|---|---|
| Strong Python | typed package, tests, CI | the product is not in `main` yet |
| Building, deploying and improving ASR models | several models and engines compared, one LoRA run | **no improvement of a model that generalises** |
| Tools and automation for the whole process | evaluation with intervals, studies that repeat themselves in CI | scattered over many documents |
| NLP, knowledge from text | none | **entities on spoken text** |
| AI assistance without losing maintainability | AGENTS.md, reviews, small pull requests | the author must be able to explain every part |
| Optional: word classes, entities, C, C++ or Java, European languages | Polish, English, Turkish | entities, word classes |

The advertisement does not mention streaming. It is still worth building, because the team works on a voice assistant, and an assistant has to react while
somebody speaks. That is our conclusion, not a requirement.

## 2. The main finding

**Fine-tuning belongs on the streaming model, so both goals share one model.**

- Our final model has little left to gain in clean Polish: Cohere makes 2.76% errors on FLEURS validation. LoRA on it would repeat the situation of E1.
- Its known weakness is **single Polish words**: 150 of 280 right with simulated microphones, 99 of 120 on real recordings (pull request #27). These words belong in every
  measurement below, because an assistant hears mostly short commands.
- [Nemotron 3.5 ASR Streaming](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) (600 M parameters, licence OpenMDW 1.1, commercial use allowed)
  has a real weakness exactly there. Its card reports, on FLEURS *test*:

| Delay of a chunk | 80 ms | 160 ms | 320 ms | 560 ms | 1.12 s |
|---|---|---|---|---|---|
| Polish | 19.88 | 18.92 | 17.48 | 16.61 | 15.15 |
| English | 9.43 | 8.88 | 8.27 | 7.99 | 7.91 |

- The `transformers` version in our lock file already runs it in chunks and calculates its training loss. No new framework is needed.
- NVIDIA reports large gains for other languages of the same group [after fine-tuning](https://huggingface.co/blog/nvidia/fine-tuning-nemotron-35-asr), with
  far more data than we can use.

**The live text is therefore a preview.** The reference system still writes the final text, so its accuracy cannot get worse.

```text
microphone -> streaming model -> grey text while speaking          (new, optional)
           -> recording -> speech detection -> Cohere -> final text  (unchanged)
```

## 3. The candidates

Times: work of the coding assistant with the waiting time for CI, then GPU hours on Kaggle (free, started by the owner). All are *estimates*; the last features of
phase 1 took 2 to 4 hours each. Reading and approving comes on top.

| | Value for the role | Effort | Main risk | Effect on the architecture | Assessment |
|---|---|---|---|---|---|
| **Streaming, Polish and English** | high | 4 to 8 h, 1 to 2 GPU h | Polish preview with one wrong word in six; two models in memory | new module and a WebSocket, off by default | **yes, first** |
| **Polish fine-tuning of the streaming model** | **highest** | 4 to 6 h, 8 to 15 GPU h | memory of a T4; no gain outside the training domain | none: another set of weights | **yes, after a feasibility test** |
| **Entities on spoken text** | high | 3 to 5 h, below 1 GPU h | errors of the ASR spoil names; inflection | one optional step after the text | **yes, small** |
| Word classes and keywords | low to medium | 1 to 2 h after the entities | looks like a list of features | same step | only if time is left |
| **One benchmark table** | high | 2 to 3 h, 1 to 2 GPU h | times from different machines | none | **yes, runs along** |
| **Page, documents, demo** | high | 3 to 5 h | free machines are slow | none | **yes, last** |
| LoRA on Cohere or Whisper | low | 3 h, 4 to 7 GPU h | repeats E1 | none | no |
| **Own C++ module for live audio** | high | 5 to 7 h | the network takes most of the time, so little is gained in total | optional package, Python version stays | **yes, after the measurement** ([plan](native-audio-plan.md)) |

## 4. Why E1 did not generalise, and what changes

Known: E1 gained at most 1.1 points on FLEURS and lost 2.6 on MLS. At a quarter of its strength the gain stayed (-1.21) and the loss disappeared (-0.20), so
it moved too far. It had seen 1,446 different sentences of one type.

| | E1 | Proposal |
|---|---|---|
| Data | FLEURS only | parliament (VoxPopuli, CC0), audiobooks (MLS, CC BY 4.0) and FLEURS, equal shares, all with simulated microphones |
| Learning rate | 3e-4 | at most a tenth of it |
| Strength | alpha / r = 2 | at most 0.5, or averaging with the original weights, fixed beforehand |
| Choice of the checkpoint | WER of the domain of the training | mean over the domains; a loss in one domain stops the run |
| Speakers | not separated, FLEURS publishes none | each speaker is in one set only: training, choice of the checkpoint, or decision |
| Success | better on FLEURS and not worse on MLS | better on two domains, not worse on the third **that training never saw**; English and short words not worse |

- **The third domain is needed.** The model card names MLS, FLEURS, VoxPopuli and Common Voice as training data of the original model, so its results on these sets may be too
  good, also for speakers that we hold back.
- **Speakers, counted on 25 December 2026:**

| Polish data | Speakers | Use |
|---|---|---|
| MLS, training part | **11, and one of them reads 64%** | training, with a limit per speaker |
| VoxPopuli, training part | 107 | training and choice of the checkpoint, divided by speaker. Its own validation part shares 43 of 48 speakers with training and is not used as it is |
| FLEURS | not published | training part for training, validation part only as a second opinion |
| **Speech-MASSIVE, validation part** | **105, nearly all native** | **decision**: spoken commands, never used for training (CC BY-NC-SA). 120 of its 2,033 recordings were already used in pull request #27 and are left out |

- Confidence intervals are drawn over speakers and not over sentences, where the speaker is known.
- **The first step is a test of 15 minutes:** do forward, backward and one optimiser step fit in 16 GB? If not, only a part of the encoder is trained.

## 5. Language analysis

- **Entities first, measured on speech.** Not "does the tool find names" but "how many does it lose because of recognition errors": the same sentences once as
  written text and once as our transcript. Speech-MASSIVE has labelled Polish commands to an assistant with audio.
- **Tools:** [GLiNER2](https://huggingface.co/fastino/gliner2-multi-v1) (Apache 2.0, 205 M parameters, runs on a processor). Polish is not promised in its card and has to be
  measured. [HerBERT NER](https://huggingface.co/pczarnik/herbert-base-ner) (CC BY 4.0) knows people, places and organisations.
- **Not used:** the Polish models of spaCy are GPL 3.0. Stanza's Polish models are trained on a treebank for non-commercial use.
- Word classes and keywords follow only if one of the tools delivers them without a further dependency.

## 6. Order and exits

| Step | Result | Continue if |
|---|---|---|
| **0. Finish phase 1** | open pull requests decided, Polish microphone test, product in `main` | the owner approves each merge |
| **1. Measure streaming** | WER and CER at three delays, time to the first word, changes of the shown text, memory, real-time factor, **time per stage** | faster than real time on the target machine |
| **2. C++ module and live preview** | page shows grey text; the old way stays the default | final text identical to the reference |
| **3. Test, then train** | feasibility, then one run with a fixed rule | section 4 |
| **4. Entities** | F1 on written text and on transcripts | a measured use |
| **5. Presentation** | one results table, model card, short film, start with one command | |
| **6. Final test, once** | the published numbers | everything else is frozen |
| If time is left | word classes and keywords | |

Steps 2 and 3 can overlap: a training run on Kaggle needs hours of waiting, not of work.

If step 1 fails, steps 2 and 3 are dropped and nothing is lost but one measurement. If step 3 fails, the negative result is published with its cause, as E1 was.

**Rules that stay:** the reference system is not replaced without a comparison on the same recordings and an approval; no final test set for any choice; free resources only;
no recordings of users are stored.

## 7. Open risks

- **Too many open pull requests.** They depend on each other, and visitors see none of it. This comes before every new feature.
- **Live text on a free machine.** Two models need more memory and time than one. If the processor is too slow, the preview needs a GPU, and the demo shows it as a film.
- **Licences:** OpenMDW asks to pass on the licence and the notices with the weights. The ready-made ONNX files of the model name no licence, so the files of NVIDIA are used.
- **Breadth instead of depth.** One improvement that is proven counts more than five features. If time is short, word classes and keywords are dropped first, then the second part of the C++ plan.

## Update of 25 December: first measurement

| Finding | Consequence |
|---|---|
| Live text with 560 ms delay runs on four cores, but has 21.7% wrong words in Polish and 20.0% in English; the reference has 4.4% and 9.0% (pull request #29) | preview only, as planned |
| Even a successful fine-tuning would leave a gap of about four times | **decided:** first measure Cohere itself as live text on a free T4 (pull request #33). The fine-tuning is postponed and stays a goal |
| Features take 0.3% of the time | **decided:** the ring buffer stays as a documented experiment. A search that prefers given names is evaluated in Python first |
| Entities | **decided:** F1 of 0.70 is the entry limit, Polish and English each for itself |
| The streaming model and the reference together need more than 16 GB without a GPU | live text needs a GPU or smaller weights |
