"""Output check, step 6: no invented place names.

Checks the summary and the section bodies (headings are checked in step 1, and the
caveats are written by code). The case to catch is a made-up place attached to a fact,
such as "Luang Prabang has CRPS 4.211" when Luang Prabang is not in the evaluation: the
number check passes, because 4.211 is a real number.

Names are found with spaCy's named entity recognition (the small English model,
``en_core_web_sm``, pinned in pyproject.toml), not with our own rules. The small model
often labels a Lao district as a person or an organisation, so every entity labelled
GPE, LOC, FAC, PERSON, ORG or NORP is read. An entity is reported when it has a
capitalised word that is not in the facts, unless the entity is a whole country name
("Laos", "Lao People's Democratic Republic", from pycountry) or the word is an acronym
or in ``_ALLOWED`` (months, weekdays, administrative words such as "Province", and the
spelled-out metric names).

It does not catch:
- a real name used for the wrong thing (that is a swap, see the stress test),
- a lower-case name, or a name inside a hyphenated word ("Bokeo-Phongsaly"),
- a name the model does not see as an entity (it found none in "Houaphanh and Bokeo
  had similar errors").
Results depend on the model version, which is why it is pinned. The model is English:
a reply in another language needs another model.

The message never repeats the word: it can be a name the model made up, and the same
rule applies to every problem message (no reply text in problems).
"""

from __future__ import annotations

import re
from functools import cache
from typing import Any

import pycountry
import spacy

from chap_llm.check.numbers import text_fields
from chap_llm.check.parse import Explanation

_MODEL = "en_core_web_sm"
_LABELS = {"GPE", "LOC", "FAC", "PERSON", "ORG", "NORP"}
_LETTERS = re.compile(r"[^\W\d_]+")  # letters in any alphabet, so "Évora" is one word

# Capitalised words that are not place names.
_ALLOWED = {
    "january", "february", "march", "april", "may", "june", "july",
    "august", "september", "october", "november", "december",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "province", "provinces", "district", "districts", "region", "regions",
    "prefecture", "prefectures", "ministry", "health", "national", "officer", "officers",
    "continuous", "ranked", "probability", "score", "mean", "absolute", "error",
    "chap", "the",
}


@cache
def _nlp() -> spacy.language.Language:
    """Loaded once, on first use. Only the entity recogniser is needed."""
    return spacy.load(_MODEL, disable=["parser", "lemmatizer"])


@cache
def _countries() -> frozenset[str]:
    names = set()
    for country in pycountry.countries:
        for attr in ("name", "common_name", "official_name"):
            value = getattr(country, attr, None)
            if value:
                names.add(_normalise(value))
    return frozenset(names)


def check_names(explanation: Explanation, facts: dict[str, Any]) -> list[str]:
    """Return one problem per field that has an invented name."""
    known = _words_in_facts(facts) | _ALLOWED
    problems: list[str] = []
    for where, text in text_fields(explanation):
        if where.endswith(".heading"):
            continue
        if any(_is_invented(ent.text, known) for ent in _nlp()(text).ents if ent.label_ in _LABELS):
            problems.append(f"{where}: a capitalised word that looks like a place name is not in the facts.")
    return problems


def _is_invented(name: str, known: set[str]) -> bool:
    if _normalise(name).removeprefix("the ") in _countries():
        return False
    return any(
        word[0].isupper() and not _is_acronym(word) and word.lower() not in known
        for word in _LETTERS.findall(name)
    )


def _is_acronym(word: str) -> bool:
    return word.isupper() or (len(word) > 2 and word[:-1].isupper() and word[-1] == "s")


def _normalise(name: str) -> str:
    return " ".join(_LETTERS.findall(name)).lower()


def _words_in_facts(facts: Any) -> set[str]:
    """Every word (lower case) in the field names and text values of the facts."""
    found: set[str] = set()
    if isinstance(facts, str):
        found.update(w.lower() for w in _LETTERS.findall(facts))
    elif isinstance(facts, dict):
        for key, value in facts.items():
            found.update(w.lower() for w in _LETTERS.findall(str(key)))
            found |= _words_in_facts(value)
    elif isinstance(facts, (list, tuple)):
        for value in facts:
            found |= _words_in_facts(value)
    return found
