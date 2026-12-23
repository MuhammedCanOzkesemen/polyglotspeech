# Data review for E3: VoxPopuli Polish

Status: **E3 is postponed; review only, no training has been started.** `facebook/voxpopuli`,
revision `42f0187`.
Text and speaker columns of the train and validation files were read in full, audio of a
240-utterance sample was analysed automatically. **The test file was not opened.**

**Assessment:** suitable as additional training data, with the filter in section 4 and the open
points in section 5. It adds speakers and vocabulary, not spontaneous speech.

## 1. Quality

| Check | Result |
|---|---|
| Size | 34,665 training utterances, 1,691 validation |
| Audio (sample) | all 16 kHz; mean 9.7 s, longest 27.2 s; no clipping |
| Speaking rate (sample) | median 2.2 words/s, 1st to 99th percentile 1.3 to 4.0: no sign of gross misalignment |
| Usable transcript | 31,365 rows (90%), where the cased text and the normalised text agree |
| Sentence start and end | 94% start with a capital, 95% end with `.`, `?` or `!` |
| Duplicate texts | 975 |
| Overlap with our evaluation data | no shared sequence of 8 words with FLEURS validation or MLS dev |

- The audio sample is 40 consecutive rows from one random part of each training file: enough to
  find systematic faults, not to estimate rare ones. Nobody has listened to it yet.
- **Agreement of the two texts does not prove that they match the audio**: both come from the same
  official record. The authors removed segments with more than 20% character error against an ASR
  system, so moderate mismatches can remain (Wang et al., 2021, section 2.2.2).
- **The filter removes every utterance with digits**, because the normalised text spells numbers
  out. Number formatting would be learned from FLEURS alone.

## 2. Coverage

| Training text | Words of MLS dev that it contains | Words of FLEURS validation |
|---|---|---|
| FLEURS | 55.3% | 70.5% |
| FLEURS + 2,841 random VoxPopuli utterances | 62.5% | 78.4% |
| FLEURS + all usable VoxPopuli | 71.8% | not measured |

This supports the reason for E3: the same amount of additional data covers clearly more vocabulary.

## 3. Speakers

| | Train | Validation |
|---|---|---|
| Speaker ids | 108 | 48 |
| Effective number (1 / sum of squared shares) | 55 | 20 |
| Share of the 10 most frequent | 30% | 55% |
| Utterances by women | 22% | 14% |

- **The speaker ids are not fully reliable.** 755 training rows have none, and 56 of 108 ids carry
  both gender labels (2.1% of rows disagree with the majority of their id). They are good enough to
  limit how much one speaker contributes, not for claims about individuals or gender.
- **The validation split is not independent of the training split**: 43 of its 48 ids also occur in
  training, although the paper describes disjoint speakers. It can show whether the model learned
  this domain, but it is no evidence for new speakers.
- All speakers are in one setting: prepared formal speech, one type of room and microphone. There
  is no dialogue, little hesitation and no information about regional accents.

## 4. Proposed selection for E3

1. The two texts agree; the text starts with a capital and ends with `.`, `?` or `!`; no quotation
   marks (E1's loops); a speaker id exists; at least 3 words; each text once. This leaves 26,241
   utterances from 107 speakers.
2. At most 30 utterances per speaker: 2,949 utterances with an effective number of 101 speakers,
   about the size of FLEURS (2,841).

Loading needs all six training files (18.7 GB), so the selection should be made once and stored as
a private dataset or notebook output, not repeated in every session.

## 5. Licence and privacy

| Item | Finding |
|---|---|
| Data | CC0 1.0 according to the authors; they also point to the European Parliament's legal notice for the original recordings |
| Legal notice | **Not verified.** The site refuses automated access. A search summary says that reuse, also commercial, is allowed with "Source: European Parliament" and conditions on partial reproduction. The maintainer should read the [page](https://www.europarl.europa.eu/legal-notice/en) before training |
| Code and models of the authors | CC BY-NC 4.0; not used here |

The recordings are public speeches of politicians, but a voice remains personal data, the
`audio_id` contains the date and time of the speech, and the content can reveal political opinions
(GDPR Art. 9). Therefore: no audio, `audio_id` or speaker id in this repository; no attempt to
identify anyone; results are reported in total only; the source is credited in the model card. This
is an engineering assessment, not legal advice.

**Before E3 starts:** (1) the maintainer confirms the legal notice; (2) 200 selected utterances are
transcribed with the base model, and the worst 30 are listened to, to estimate how many transcripts
do not match the audio; (3) the diagnosis of E1 has been read
([e1-diagnosis-plan.md](e1-diagnosis-plan.md)).

## 6. Alternatives

| Data | Why not first |
|---|---|
| MLS Polish train (CC BY 4.0, 103.6 h, 11 speakers) | no casing or punctuation; MLS dev would stop being out of domain |
| Common Voice Polish (CC0) | 91 training speakers, short read sentences, only 13% with final punctuation; worth using later for microphone variety |
| BIGOS v2 (CC BY-SA 4.0, access on request) | a collection of other corpora: each part's licence and any overlap with our evaluation data must be checked first |

## Reference

C. Wang et al. (2021), [*VoxPopuli: A Large-Scale Multilingual Speech Corpus for Representation
Learning, Semi-Supervised Learning and Interpretation*](https://arxiv.org/abs/2101.00390), ACL.
