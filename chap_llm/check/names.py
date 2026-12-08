"""Output check, step 6: no invented place names.

Checks the summary and the section bodies (headings are checked in step 1, and the
caveats are written by code). The case to catch is a made-up place attached to a fact,
such as "Luang Prabang has CRPS 4.211" when Luang Prabang is not in the evaluation: the
number check passes, because 4.211 is a real number.

Narrow on purpose: a missed name is better than a false alarm on a good reply. A name
is one or more capitalised words. It is read only in a place position:
1. after a place word such as "in", "at", "for" or "than" ("larger in Luang Prabang",
   "in the Phongsaly district"),
2. after "and", "or" or a comma, in a sentence that names a known location
   ("Bokeo and Phongsaly"),
3. at the start of a sentence, list item or clause, directly before a verb such as
   "has" or "had", in a sentence that has a number ("Phongsaly has CRPS 4.211").
A name in a place position is reported when it has a word that is not in the facts,
unless it also has a known location word ("Only Bokeo"), is a whole country name
("Laos", "Viet Nam", from pycountry), or every unknown word is an acronym or in
``_ALLOWED`` (months, weekdays, and words such as "Province" or "Ministry").

It does not catch:
- a real name used for the wrong thing (that is a swap, see the stress test),
- a lower-case name, or a name inside a hyphenated word ("Bokeo-Phongsaly"),
- a name outside the positions above ("Phongsaly appeared only twice"),
- "Phongsaly has a low error": the verb rule needs a number in the sentence.

The message never repeats the word: it can be a name the model made up, and the same
rule applies to every problem message (no reply text in problems).
"""

from __future__ import annotations

import re
from typing import Any

import pycountry

from chap_llm.check.numbers import text_fields
from chap_llm.check.parse import Explanation

_LETTERS = re.compile(r"[^\W\d_]+")  # letters in any alphabet, so "Évora" is one word

# One or more capitalised words separated by single spaces, not part of a hyphenated word.
_WORD = r"[^\W\d_a-z][^\W\d_]*"
_NAME = re.compile(rf"(?<![\w-]){_WORD}(?: {_WORD})*(?![\w-])")

_PLACE_WORDS = {
    "in", "at", "for", "across", "than", "from", "within", "between", "including",
    "near", "along", "versus", "vs",
}
_LIST_WORDS = {"and", "or"}
_VERB_AFTER = re.compile(r"\s+(?:has|had|shows|showed|recorded|reported|reached)\b")
_CLAUSE_START = re.compile(r"(?:^|[:;,(\-–—•*]|\d[.)]|\b(?:and|but|while|whereas))\s*$")
_SENTENCES = re.compile(r"(?<=[.!?])\s+|\n+")
_WORD_BEFORE = re.compile(r"([^\W\d_]+)\s+(?:the\s+)?$", re.IGNORECASE)

# Not place names, even in a place position.
_ALLOWED = {
    "january", "february", "march", "april", "may", "june", "july",
    "august", "september", "october", "november", "december",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "province", "provinces", "district", "districts", "region", "regions",
    "prefecture", "prefectures", "ministry", "health", "national", "officer", "officers",
}


def _country_names() -> set[str]:
    names: set[str] = set()
    for country in pycountry.countries:
        for attr in ("name", "common_name", "official_name"):
            value = getattr(country, attr, None)
            if value:
                names.add(" ".join(_LETTERS.findall(value)).lower())
    return names


_COUNTRIES = _country_names()


def check_names(explanation: Explanation, facts: dict[str, Any]) -> list[str]:
    """Return one problem per field that has an invented name in a place position."""
    known = _words_in_facts(facts) | _ALLOWED
    locations = _location_words(facts)
    problems: list[str] = []
    for where, text in text_fields(explanation):
        if where.endswith(".heading"):
            continue
        if any(_has_invented_name(sentence, known, locations) for sentence in _SENTENCES.split(text)):
            problems.append(f"{where}: a capitalised word that looks like a place name is not in the facts.")
    return problems


def _has_invented_name(sentence: str, known: set[str], locations: set[str]) -> bool:
    names_a_location = bool(set(w.lower() for w in _LETTERS.findall(sentence)) & locations)
    has_number = any(c.isdigit() for c in sentence)
    for match in _NAME.finditer(sentence):
        words = match.group(0).split(" ")
        before = sentence[: match.start()]
        if len(words) > 1 and words[0].lower() in _PLACE_WORDS:  # "In Luang Prabang ..."
            words, before = words[1:], before + words[0] + " "
        if not _is_invented(words, known, locations):
            continue
        previous = _previous_word(before)
        if previous in _PLACE_WORDS:
            return True
        if names_a_location and (previous in _LIST_WORDS or before.rstrip().endswith(",")):
            return True
        if has_number and _CLAUSE_START.search(before) and _VERB_AFTER.match(sentence, match.end()):
            return True
    return False


def _is_invented(words: list[str], known: set[str], locations: set[str]) -> bool:
    lower = [w.lower() for w in words]
    if " ".join(lower) in _COUNTRIES or set(lower) & locations:
        return False
    return any(not _is_acronym(w) and w.lower() not in known for w in words)


def _is_acronym(word: str) -> bool:
    return word.isupper() or (len(word) > 2 and word[:-1].isupper() and word[-1] == "s")


def _previous_word(before: str) -> str:
    """The word directly before a name, skipping one "the" ("in the Phongsaly district")."""
    match = _WORD_BEFORE.search(before)
    return match.group(1).lower() if match else ""


def _location_words(facts: dict[str, Any]) -> set[str]:
    words: set[str] = set()
    for entry in facts.get("locations") or []:
        if isinstance(entry, dict) and isinstance(entry.get("location"), str):
            words.update(w.lower() for w in _LETTERS.findall(entry["location"]))
    words.discard("prefecture")
    return words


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
