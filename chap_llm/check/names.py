"""Output check, step 6: no invented place names.

Checks the summary and the section bodies (headings are checked in step 1, and the
caveats are written by code). The case to catch is a made-up place attached to a fact,
such as "Luang Prabang has CRPS 4.211" when Luang Prabang is not in the evaluation: the
number check passes, because 4.211 is a real number.

Names are found with spaCy's named entity recognition (the small English model,
``en_core_web_sm``, pinned in pyproject.toml). Which entities are read:
- places (GPE, LOC, FAC): always;
- persons and organisations (PERSON, ORG): only right after a place word ("in", "than",
  ...) or right before a verb such as "has" or "had". The small model often labels a
  Lao district as a person, but it also labels words like "Malaria" as an organisation,
  so these labels need the position to count;
- nationalities (NORP) are never read: "Laotian", "Bayesian" and "Gaussian" are not places.
An entity that is read is reported when it has a capitalised word that is not in the
facts, unless the entity is a whole country name ("Laos", "Lao People's Democratic
Republic", from pycountry) or the word is an acronym or in ``_ALLOWED`` (months, weekdays,
administrative words such as "Province" or "Capital", and the spelled-out metric names).

It does not catch:
- a real name used for the wrong thing (that is a swap, see the stress test),
- a different real place whose words are all in the facts: "Vientiane Province" passes
  when the facts have "Vientiane[prefecture]", although they are two Lao provinces.
  Telling them apart needs the country's geography, which the facts do not have,
- a lower-case name, or a name inside a hyphenated word ("Bokeo-Phongsaly"),
- a name the model does not see as an entity (it found none in "Houaphanh and Bokeo
  had similar errors"), or sees as a person or organisation outside the positions above.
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

from chap_llm.check.numbers import text_fields
from chap_llm.check.parse import Explanation

_MODEL = "en_core_web_sm"
_PLACE_LABELS = {"GPE", "LOC", "FAC"}
_NAME_LABELS = {"PERSON", "ORG"}  # read only in a place position
_PLACE_WORDS = {
    "in", "at", "for", "across", "than", "from", "within", "between", "including",
    "near", "along", "versus", "vs",
}
_VERBS = {"has", "had", "have", "shows", "showed", "recorded", "reported", "reached", "saw", "appeared"}
_LETTERS = re.compile(r"[^\W\d_]+")  # letters in any alphabet, so "Évora" is one word

# Capitalised words that are not place names.
_ALLOWED = {
    "january", "february", "march", "april", "may", "june", "july",
    "august", "september", "october", "november", "december",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "province", "provinces", "district", "districts", "region", "regions",
    "prefecture", "prefectures", "capital", "city",
    "ministry", "health", "public", "national", "officer", "officers",
    # seasons
    "rainy", "dry", "wet", "season", "seasons",
    # metric names, also for audiences whose facts do not contain them
    "continuous", "ranked", "probability", "score", "mean", "absolute", "error",
    "sensitivity", "specificity", "coverage", "calibration", "precision", "recall",
    "bias", "accuracy",
    "chap", "the",
}


# A direction word is allowed only in front of a real place: a country, a large region,
# or a location from the facts ("Northern Laos", "Southeast Asia", "Southern Bokeo").
# "Southern Province" on its own is still read as a possible invented place.
_DIRECTIONS = {
    "north", "south", "east", "west", "northern", "southern", "eastern", "western", "central",
    "northeast", "northwest", "southeast", "southwest", "upper", "lower",
}
_REGIONS = {"asia", "africa", "europe", "america", "americas", "oceania", "mekong", "mekong region"}


@cache
def _nlp() -> Any:
    """Loaded once, on first use, so importing the check package does not load spaCy."""
    import spacy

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
    places = _location_words(facts)
    problems: list[str] = []
    for where, text in text_fields(explanation):
        if where.endswith(".heading"):
            continue
        doc = _nlp()(text)
        if any(_is_read(ent, doc) and _is_invented(ent.text, known, places) for ent in doc.ents):
            problems.append(f"{where}: a capitalised word that looks like a place name is not in the facts.")
    return problems


def _is_read(ent: Any, doc: Any) -> bool:
    if ent.label_ in _PLACE_LABELS:
        return True
    if ent.label_ not in _NAME_LABELS:
        return False
    before = ent.start - 1
    if before >= 0 and doc[before].lower_ == "the":
        before -= 1
    after_place_word = before >= 0 and doc[before].lower_ in _PLACE_WORDS
    before_verb = ent.end < len(doc) and doc[ent.end].lower_ in _VERBS
    return after_place_word or before_verb


def _is_invented(name: str, known: set[str], places: set[str]) -> bool:
    words = _normalise(name).removeprefix("the ").split()
    core = words
    while core and core[0] in _DIRECTIONS:
        core = core[1:]
    if " ".join(core) in _countries() or " ".join(core) in _REGIONS:
        return False
    if core is not words:  # a direction word: allowed only in front of a known location
        return not (set(core) & places)
    return any(
        word[0].isupper() and not _is_acronym(word) and word.lower() not in known
        for word in _LETTERS.findall(name)
    )


def _location_words(facts: dict[str, Any]) -> set[str]:
    """The words of the location names in the facts, without words such as "prefecture"."""
    words: set[str] = set()
    for entry in facts.get("locations") or []:
        if isinstance(entry, dict) and isinstance(entry.get("location"), str):
            words.update(w.lower() for w in _LETTERS.findall(entry["location"]))
    return words - _ALLOWED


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
