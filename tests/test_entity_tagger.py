from __future__ import annotations

import sys
from typing import Any

import pytest

from polyglotspeech.entities import GLINER_SETTINGS, EntityKind, GlinerTagger
from polyglotspeech.languages import Language


class _Model:
    def __init__(self, entities: dict[str, list[dict[str, Any]]]) -> None:
        self.entities = entities
        self.calls: list[tuple[str, Any, dict[str, Any]]] = []

    def extract_entities(self, text: str, labels: Any, **options: Any) -> dict[str, Any]:
        self.calls.append((text, labels, options))
        return {"entities": self.entities}


def test_entities_are_parts_of_the_unchanged_text_in_its_order() -> None:
    text = "Zadzwoń jutro do Anny."
    model = _Model(
        {
            "osoba": [{"text": "Anny", "start": 17, "end": 21, "confidence": 0.9}],
            "data": [{"text": "jutro", "start": 8, "end": 13, "confidence": 0.95}],
            "firma": [],
        }
    )
    found = GlinerTagger(model).find(text, Language.POLISH)
    assert [(entity.kind, entity.text) for entity in found] == [
        (EntityKind.DATE, "jutro"),
        (EntityKind.PERSON, "Anny"),
    ]
    assert all(text[entity.start : entity.end] == entity.text for entity in found)
    assert "Anny" not in repr(found)
    ((_, labels, options),) = model.calls
    assert labels == list(GLINER_SETTINGS[Language.POLISH].labels)
    assert options["threshold"] == 0.7


def test_descriptions_and_labels_belong_together() -> None:
    model = _Model({})
    assert GlinerTagger(model).find("Call Anna.", Language.ENGLISH) == []
    assert model.calls[0][1] == GLINER_SETTINGS[Language.ENGLISH].descriptions
    for settings in GLINER_SETTINGS.values():
        assert set(settings.labels.values()) == set(EntityKind)
        if settings.descriptions:
            assert set(settings.descriptions) == set(settings.labels)


def test_an_empty_text_needs_no_model_and_turkish_has_no_settings() -> None:
    model = _Model({})
    assert GlinerTagger(model).find("  ", Language.POLISH) == []
    with pytest.raises(ValueError, match="tr"):
        GlinerTagger(model).find("Merhaba", Language.TURKISH)
    assert model.calls == []


def test_without_the_package_loading_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "gliner2", None)
    with pytest.raises(ImportError):
        GlinerTagger.load()
