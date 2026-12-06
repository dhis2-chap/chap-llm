"""Output check, step 5: every caveat code in the facts must be reflected in the caveats text.

The prompt rule is: "Every code in 'caveats' must be reflected in the 'caveats' text."
The facts list codes such as short_baseline or few_splits. The model may write the
code itself or put it in its own words, so each code has a few words that count as
mentioning it. A code is covered if the caveats text contains the code, the code
with spaces ("few splits"), or one of the words below.

What it does not catch: a caveat that is mentioned but explained wrongly. The word
list is also loose on purpose (the word "split" covers few_splits), because a missed
problem is better than a false alarm on a correct reply.
"""

from __future__ import annotations

import re
from typing import Any

from chap_llm.check.parse import Explanation

# Regex alternatives that count as mentioning each code (case-insensitive).
_MENTIONS = {
    "backtest_only": r"backtest|past performance|historical|retrospective",
    "thresholds_unvalidated": r"unvalidated|unverified|not (?:\w+ ){0,3}(?:validated|verified)|provisional|preliminary",
    "short_baseline": r"baseline|\d+ years? of (?:past |historical )?data|years? requested|requested years?",
    "no_outbreaks": r"no outbreaks?|no cases? (?:was|were) (?:an )?outbreaks?|outbreaks? (?:did not|never) occur",
    "few_outbreaks": r"few (?:\w+ )?outbreaks?|only \d+ outbreaks?|small number of outbreaks",
    "no_non_outbreaks": r"non-outbreak|specificity|false alarms?|false positives?",
    "few_non_outbreaks": r"non-outbreak|specificity|false alarms?|false positives?",
    "small_evaluation_sample": r"small|sample|few cases",
    "few_splits": r"split",
    "accuracy_unclassified": r"unclassified|(?:not|cannot|could not|can not) (?:be )?rated|unrated|no claim",
    "model_version_unknown": r"version",
}


def check_caveats(explanation: Explanation, facts: dict[str, Any]) -> list[str]:
    """Return one problem per caveat code in the facts that the caveats text does not mention."""
    text = explanation.caveats.lower()
    problems: list[str] = []
    codes = facts.get("caveats") or []
    if isinstance(codes, str):
        codes = [codes]
    for code in codes:
        if not isinstance(code, str):
            problems.append("caveats: the facts hold a caveat that is not a plain code, so it cannot be checked.")
            continue
        words = [re.escape(code), re.escape(code.replace("_", " "))]
        if code in _MENTIONS:
            words.append(_MENTIONS[code])
        if not re.search("|".join(words), text, re.IGNORECASE):
            problems.append(f"caveats: the facts list the caveat '{code}', but the text does not mention it.")
    return problems
