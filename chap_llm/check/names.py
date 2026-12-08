"""Output check, step 6: no place names that are not in the facts.

Checks the summary and the section bodies (headings are checked in step 1, and the
caveats are written by code).
A capitalised word in the middle of a sentence that does not appear anywhere in the facts
is reported as a possible invented place name. A capitalised word at the start of a
sentence is reported only when it is followed by a verb that names usually take
("Phongsaly has a CRPS of ..."), because every sentence starts with a capital. The start
of a list item (after "-", "•", "1)") or of a quote counts as the start of a sentence.

Words that are never reported:
- words that appear anywhere in the facts (field names and text values),
- acronyms, also in the plural ("CRPS", "MAEs"),
- ``_ALLOWED``: months, weekdays, and administrative words such as "Province" or
  "Ministry" that go with a real place name,
- the words of every country name (from pycountry, for example "Laos" or "Viet Nam"):
  the facts do not hold the country, and naming it is not an invented location,
- at the start of a sentence, ordinary words in ``_NOT_NAMES`` ("Results showed ...").

Loose on purpose: a missed name is better than a false alarm. It does not catch:
- a real name used for the wrong thing (that is a swap, see the stress test),
- a lower-case name,
- a single-word name that starts a sentence and is not followed by one of the verbs,
- an invented name that is also a word of a country name ("Georgia", "Guinea").
It can still raise a false alarm on another capitalised word that the facts do not
contain. The prompts say to use only the names in the facts, so such a reply is
reported on purpose.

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
_PLURAL_ACRONYM = re.compile(r"[A-Z]{2,}s")

# Words that are not place names, written with a capital in the middle of a sentence.
_ALLOWED = {
    "chap", "json",
    "january", "february", "march", "april", "may", "june", "july",
    "august", "september", "october", "november", "december",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "province", "provinces", "district", "districts", "region", "regions",
    "prefecture", "prefectures", "ministry", "health", "national", "country",
}


def _country_words() -> set[str]:
    words: set[str] = set()
    for country in pycountry.countries:
        for attr in ("name", "common_name", "official_name"):
            words.update(w.lower() for w in _LETTERS.findall(getattr(country, attr, "") or ""))
    return words


_COUNTRY_WORDS = _country_words()

# A sentence that starts with a name usually continues with one of these verbs.
_CAPITALISED = r"[^\W\d_a-z][^\W\d_]*"
_NAME_THEN_VERB = re.compile(
    rf"^{_CAPITALISED}(?:\s+{_CAPITALISED})*\s+(?:has|had|shows|showed|recorded|reported|reached)\b"
)

# Ordinary words that start a sentence, even when they are followed by one of those verbs.
_NOT_NAMES = {
    "it", "this", "that", "there", "these", "those", "each", "both", "overall",
    "everything", "nothing", "all", "none", "most", "some", "many", "few", "several",
    "neither", "either", "every", "any", "one", "we", "they", "he", "she",
    "results", "result", "forecasts", "forecast", "predictions", "prediction",
    "performance", "accuracy", "error", "errors", "data", "evaluation", "model",
    "system", "alerts", "alert", "outbreaks", "outbreak", "threshold", "testing",
    "analysis", "reliability", "detection", "locations", "location", "sensitivity",
    "specificity", "coverage", "calibration", "bias",
}

# A list item or a quote starts here, so the next word may have a capital.
_SENTENCE_END = ".!?:;\n-–—•·*"
_LIST_NUMBER = re.compile(r"(?:^|\s)\(?\d+\)$")
_OPENING_QUOTE = "\"'“‘«"  # not "(": "in (Luang Prabang)" is still mid-sentence


def check_names(explanation: Explanation, facts: dict[str, Any]) -> list[str]:
    """Return one problem per field that has a place-like word that is not in the facts."""
    known = _words_in_facts(facts) | _ALLOWED | _COUNTRY_WORDS
    problems: list[str] = []
    for where, text in text_fields(explanation):
        if where.endswith(".heading"):
            continue
        if _unknown_names(text, known):
            problems.append(f"{where}: a capitalised word that looks like a place name is not in the facts.")
    return problems


def _unknown_names(text: str, known: set[str]) -> bool:
    for match in _LETTERS.finditer(text):
        word = match.group(0)
        if len(word) < 2 or not word[0].isupper() or word.isupper() or _PLURAL_ACRONYM.fullmatch(word):
            continue  # lower case, one letter, or an acronym such as CRPS or MAEs
        if word.lower() in known:
            continue
        if not _starts_sentence(text[: match.start()]):
            return True
        if word.lower() not in _NOT_NAMES and _NAME_THEN_VERB.match(text[match.start():]):
            return True
    return False


def _starts_sentence(before: str) -> bool:
    """True when the text before a word ends a sentence, a list marker or an opening quote."""
    if before[-1:] in tuple(_OPENING_QUOTE):
        return True
    before = before.rstrip(" \t")
    return before == "" or before[-1] in _SENTENCE_END or bool(_LIST_NUMBER.search(before))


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
