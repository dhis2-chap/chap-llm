"""Output check, step 4: status words must come from the facts.

The facts carry classes such as low_error, well_calibrated or intervals_too_wide,
and caveat codes such as short_baseline. Any snake_case word in the text must be a
value or a field name in the facts, so an invented or misspelled class (high_error
when the facts have none) is caught.

The prompt asks for plain words instead of these codes ("the error was low", not
low_error), because the codes are hard to read. So this check only catches a code the
model writes anyway. It cannot check plain words.

What it does not catch:
- a status in plain words that contradicts the facts ("the error was high" when the
  facts say low_error). This is left to the eval harness;
- a real status attached to the wrong thing (saying intervals_too_wide about the
  80% band when the facts say it about the 50% band).
"""

from __future__ import annotations

import re
from typing import Any

from chap_llm.check.numbers import text_fields
from chap_llm.check.parse import Explanation

# lower-case words joined by underscores: low_error, crps_norm, short_baseline
_SNAKE_WORD = re.compile(r"\b[a-z]+(?:_[a-z0-9]+)+\b")


def check_statuses(explanation: Explanation, facts: dict[str, Any]) -> list[str]:
    """Return one problem per snake_case word in the text that is not in the facts."""
    allowed = _words_in_facts(facts)
    problems: list[str] = []
    for where, text in text_fields(explanation):
        reported: set[str] = set()
        for word in _SNAKE_WORD.findall(text):
            if word in allowed or word in reported:
                continue
            reported.add(word)
            problems.append(f"{where}: a snake_case word is not a status, code or field in the facts.")
    return problems


def _words_in_facts(facts: Any) -> set[str]:
    """Every snake_case word among the field names and text values of the facts."""
    found: set[str] = set()
    if isinstance(facts, str):
        found.update(_SNAKE_WORD.findall(facts))
    elif isinstance(facts, dict):
        for key, value in facts.items():
            found.update(_SNAKE_WORD.findall(str(key)))
            found |= _words_in_facts(value)
    elif isinstance(facts, (list, tuple)):
        for value in facts:
            found |= _words_in_facts(value)
    return found
