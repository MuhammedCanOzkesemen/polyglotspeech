"""Names of persons, organisations and places, and dates, in a finished text. Optional.

A tagger reads text and never sound, and it cannot change the text. It needs a package that is not
a dependency of the project: requirements/entities.txt. Texts and finds are personal data: nothing
is stored or logged.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Protocol

from polyglotspeech.languages import Language

GLINER = ("fastino/gliner2-multi-v1", "ce747d79a8e362d3dee0b0b26d1201f7f1a8615a")  # Apache 2.0


class EntityKind(StrEnum):
    PERSON = "person"
    ORGANISATION = "organisation"
    PLACE = "place"
    DATE = "date"
    TIME = "time"


@dataclass(frozen=True, slots=True)
class Entity:
    """Part of a text. The words are left out of ``repr``, so they cannot reach a log."""

    kind: EntityKind
    text: str = field(repr=False)
    start: int  # characters in the unchanged text
    end: int
    score: float


SHOWN_KINDS = (EntityKind.PERSON, EntityKind.ORGANISATION, EntityKind.PLACE, EntityKind.DATE)
# Languages that met the limits of the plan on speakers who were not used to choose the settings.
# The others are an experiment, and the page says so.
ACCEPTED_LANGUAGES: frozenset[Language] = frozenset()


class EntityTagger(Protocol):
    """Anything that finds entities in a text of a known language."""

    def find(self, text: str, language: Language) -> list[Entity]: ...


@dataclass(frozen=True, slots=True)
class TaggerSettings:
    """Labels as the model reads them, with an optional description, and the least score."""

    labels: Mapping[str, EntityKind]
    threshold: float
    descriptions: Mapping[str, str] | None = None


# Chosen on the first half of the speakers (docs/entities-first-look.md). Turkish was not examined.
GLINER_SETTINGS = {
    Language.POLISH: TaggerSettings(
        {
            "osoba": EntityKind.PERSON,
            "miejsce": EntityKind.PLACE,
            "data": EntityKind.DATE,
            "godzina": EntityKind.TIME,
            "firma": EntityKind.ORGANISATION,
        },
        0.7,
    ),
    Language.ENGLISH: TaggerSettings(
        {
            "person": EntityKind.PERSON,
            "place": EntityKind.PLACE,
            "date": EntityKind.DATE,
            "time": EntityKind.TIME,
            "business": EntityKind.ORGANISATION,
        },
        0.8,
        {
            "person": "name of a person",
            "place": "city, country, street or another place",
            "date": "a day, weekday, month or year, also relative like tomorrow or next week",
            "time": "time of the day or a duration",
            "business": "name of a shop, restaurant or company",
        },
    ),
}


class GlinerTagger:
    """GLiNER2 multi. Use :meth:`load`; the constructor takes the model, which keeps it testable."""

    def __init__(self, model: Any) -> None:
        self._model = model

    @classmethod
    def load(cls) -> GlinerTagger:
        """Load the pinned model. It runs on the CPU.

        Raises:
            ImportError: If the packages of requirements/entities.txt are not installed.
        """
        from gliner2 import AutoExtractor  # optional
        from huggingface_hub import snapshot_download

        repository, revision = GLINER
        return cls(AutoExtractor.from_pretrained(snapshot_download(repository, revision=revision)))

    def find(self, text: str, language: Language) -> list[Entity]:
        """The entities in the order of the text.

        Raises:
            ValueError: If no settings were chosen for the language.
        """
        settings = GLINER_SETTINGS.get(language)
        if settings is None:
            raise ValueError(f"No settings for {language.value}")
        if not text.strip():
            return []
        answer = self._model.extract_entities(
            text,
            dict(settings.descriptions) if settings.descriptions else list(settings.labels),
            threshold=settings.threshold,
            include_confidence=True,
            include_spans=True,
        )
        found = [
            Entity(
                settings.labels[label],
                text[item["start"] : item["end"]],
                int(item["start"]),
                int(item["end"]),
                float(item["confidence"]),
            )
            for label, items in answer["entities"].items()
            for item in items
        ]
        return sorted(found, key=lambda entity: (entity.start, entity.end))
