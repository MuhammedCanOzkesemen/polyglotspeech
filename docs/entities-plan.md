# Names, places and dates in spoken Polish and English: architecture and plan

Status: **plan. No code, no new dependency, nothing connected to the product.** It starts after the Polish microphone test and the decision about fine-tuning.

## 1. The question

Finding a name in clean text is a solved exercise. The question of this project is: **how many names, places and dates are lost because the speech recognition wrote them wrong, and what would help more, a better tagger or a better recogniser?** The result is a number for each cause, not another feature.

## 2. Place in the system

```text
sound -> speech detection -> recogniser -> checks -> text shown to the user      (unchanged)
                                                       |
                                                       +-> EntityTagger -> marks below the text
```

```python
@dataclass(frozen=True, slots=True)
class Entity:
    kind: str  # person, place, organisation, date, time
    start: int  # characters in the unchanged text
    end: int
    score: float


class EntityTagger(Protocol):
    def find(self, text: str, language: Language) -> list[Entity]: ...
```

| Rule | Reason |
|---|---|
| The tagger gets text and never sound, and it can never change the text | the product of today cannot get worse |
| It runs after the text was shown, as a separate request, and only when it is switched on | no added waiting time, no memory for users who do not need it |
| A failure of the tagger is reported and leaves the text alone | reliability |
| Nothing is stored; entities are personal data as well | GDPR, rule of this project |
| Text of refused recordings is not tagged | no entities from noise |

## 3. Data

[Speech-MASSIVE](https://huggingface.co/datasets/FBK-MT/Speech-MASSIVE), Polish validation: 2,024 confirmed recordings of commands by 105 people, with entities marked by people. CC BY-NC-SA 4.0: used to evaluate, never to train, and not copied into this repository. The test split stays closed.

| Our kind | Marks of the data | Number |
|---|---|---:|
| date | `date` | 337 |
| place | `place_name` | 208 |
| time | `time` | 137 |
| person | `person` | 132 |
| organisation | `business_name` | 57 |

- The speakers are divided once: one half to choose labels and thresholds, the other half for the reported numbers. That leaves about 30 organisations, **too few for a conclusion about this kind**.
- Marks of other kinds can contain names ("muzyka santany" is a list, `artist_name` is a singer). A find inside such a mark counts neither as right nor as wrong.

**English is evaluated separately**, with [SLURP](https://github.com/pswietojanski/slurp): commands of the same kind (Speech-MASSIVE goes back to it), spoken by people and recorded close and far from the microphone, with marked entities. Texts CC BY 4.0, sound CC BY-NC 4.0, so it is used to evaluate and never to train. Development part only. The recordings of people are a download of 3.9 GB from [Zenodo](https://zenodo.org/record/4274930); the synthetic ones are not used.

## 4. The trap: small letters

The texts of this data have **no capitals and no punctuation**, and numbers are written as words. Our recogniser writes capitals and punctuation. A tagger trained on Wikipedia uses capitals, so "written text against transcript" would mix two effects and could even show that recognition errors *help*. Therefore three versions of the same sentences:

| Version | What it shows |
|---|---|
| A. correct text of the data, small letters | the tagger alone |
| B. our transcript, normalised to small letters | A minus B = **loss by recognition errors** |
| C. our transcript as it is written | C minus B = value of capitals and punctuation |

An entity is right if its kind and its normalised words are equal to the marked ones. A second number accepts overlapping words, because "o piątej" and "piątej" are both reasonable borders. Numbers written as digits ("17:00") are compared after the normalisation of this project; what remains different is counted separately and not hidden in "recognition errors".

## 5. Candidates

| | Kinds | Size | Licence | Known weakness |
|---|---|---:|---|---|
| Word list from the first half of the speakers | all five | none | own | knows only what it has seen; **the lower limit that a model has to beat clearly** |
| [HerBERT NER](https://huggingface.co/pczarnik/herbert-base-ner) @ `8770e1d` | person, place, organisation | 0.5 GB | CC BY 4.0 | trained on automatically marked Wikipedia with capitals: probably weak on A and B |
| [GLiNER2 multi](https://huggingface.co/fastino/gliner2-multi-v1) @ `ce747d7` | any, by name | 1.2 GB | Apache 2.0 | **its card does not list Polish**; needs the package `gliner2` (Apache 2.0) |

Not used: spaCy for Polish (GPL 3.0) and Stanza for Polish (trained on data that forbids commercial use). Weights are loaded from safetensors at the pinned commit, never from the pickle file that HerBERT also offers. Both run on the processor in GitHub Actions, without a GPU and without cost. `gliner2` is installed for the measurement only, and enters the lockfile only if it is chosen.

## 6. Measurement

1. Transcripts of the 2,024 recordings with the reference system (Cohere), four parallel machines.
2. Labels and thresholds are chosen on the first half of the speakers, on version A only.
3. One run on the second half: precision, recall and F1 for each kind on A, B and C, with 95% intervals over speakers; time and memory.
4. Every entity that is found on A and lost on B is put in one class by a script: a word is wrong, only the ending is wrong, a word is missing, number format, other.

**Decision, fixed now, for Polish and English each for itself.** One language can pass while the other does not, and no average of both is reported:

| Result | Consequence |
|---|---|
| F1 on C at least 0.70 for persons, places and dates together, and its interval above the word list | connect it as an option **for this language**, in its own pull request. 0.70 is the entry limit agreed on 25 December, not the goal |
| Below that | publish the result, connect nothing |
| At least a quarter of the entities is lost by recognition errors | a search that prefers given names becomes the next topic, first in Python (section 7) |
| Persons or places clearly below dates on B | names get their own number in the evaluation of the fine-tuning |

0.70 is a judgement, not taken from a source: with fewer than seven of ten right, marks in the page annoy more than they help.

## 7. Names that the recogniser should know: Python first

Decided on 25 December: the idea is evaluated in Python before any C++ is written. The search of Cohere in `transformers` allows a bonus for the word pieces of given names at every step, so no new search is needed for the first answer.

| Question | Measured by |
|---|---|
| Does it help? | names right, on recordings that contain a name of the list; lists of 10, 100 and 1,000 names, most of them not spoken |
| Does it harm? | WER of the same recordings without the list, and names written although nobody said them |
| What does it cost? | extra time per sentence, median and 99% |

**Fixed limits, each language for itself:** at least a third of the lost names comes back with 100 names in the list, at most 0.5% of the recordings get a name that nobody said, and the WER is not worse by more than 0.1 points. The bonus is chosen on the first half of the speakers.

**C++ follows only if** this works *and* the Python version adds more than 10% to the time of a sentence. Otherwise Python stays.

## 8. Work

| Step | Time |
|---|---|
| Transcripts and three text versions, with tests | about 1 h |
| Both taggers behind the interface, comparison, workflow | 1 to 2 h |
| Result and decision | about 1 h |
| Page, only after a positive decision | 1 h |
| Names in the search, Python only (section 7) | 2 to 3 h, about 1 h on a free GPU |

*Estimates.* The reader for the data already exists on the streaming branch (`data/commands.py`), so this work starts after that branch is merged. Word classes and keywords stay out until this result is known.
