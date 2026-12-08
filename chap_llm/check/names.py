"""Output check, step 6: no place names that are not in the facts.

Checks the summary and the section bodies (headings are checked in step 1, and the
caveats are written by code).
A capitalised word in the middle of a sentence that does not appear anywhere in the facts
is reported as a possible invented place name. A capitalised word at the start of a
sentence is reported only when it is followed by a verb that names usually take
("Phongsaly has a CRPS of ..."), because every sentence starts with a capital.

Loose on purpose: a missed name is better than a false alarm. It does not catch:
- a real name used for the wrong thing (that is a swap, see the stress test),
- a lower-case name,
- a single-word name that starts a sentence and is not followed by one of the verbs.
It can raise a false alarm on a real word that the facts do not contain and that is not
in ``_ALLOWED``, for example the name of the country. The prompts say to use only the
names in the facts, so such a reply is reported on purpose.

The message never repeats the word: it can be a name the model made up, and the same
rule applies to every problem message (no reply text in problems).
"""

from __future__ import annotations

import re
from typing import Any

from chap_llm.check.numbers import text_fields
from chap_llm.check.parse import Explanation

_LETTERS = re.compile(r"[A-Za-z]+")

# Words that are not place names, written with a capital in the middle of a sentence.
_ALLOWED = {
    "chap", "json", "january", "february", "march", "april", "may", "june", "july",
    "august", "september", "october", "november", "december",
}

# A sentence that starts with a name usually continues with one of these verbs.
_NAME_THEN_VERB = re.compile(
    r"^[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\s+(?:has|had|shows|showed|recorded|reported|reached)\b"
)

# Not names, even when they are followed by one of those verbs.
_NOT_NAMES = {"it", "this", "that", "there", "these", "those", "each", "both", "overall", "everything", "nothing"}


def check_names(explanation: Explanation, facts: dict[str, Any]) -> list[str]:
    """Return one problem per field that has a place-like word that is not in the facts."""
    known = _words_in_facts(facts) | _ALLOWED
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
        if len(word) < 2 or not word[0].isupper() or word.isupper():
            continue  # lower case, one letter, or an acronym such as CRPS
        if word.lower() in known:
            continue
        before = text[: match.start()].rstrip(" \"'([")
        starts_sentence = before == "" or before[-1] in ".!?:;\n"
        if not starts_sentence:
            return True
        if word.lower() not in _NOT_NAMES and _NAME_THEN_VERB.match(text[match.start():]):
            return True
    return False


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
