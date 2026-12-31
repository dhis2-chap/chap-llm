"""Output check, evaluation: what the text says about the baseline model agrees with the facts.

The Modeling App shows "Does it beat a simple baseline?" next to the explanation. A text that says the model
beats the baseline when the check on the page says it is worse makes the reader distrust both. So every claim
that compares the model with the baseline must match ``baseline_comparison.status``, and a text may not compare
the model with a baseline at all when the facts have no baseline comparison.

A claim is found from wording that ties "better", "worse", "beats" and so on to the baseline: "worse than the
baseline", "does not beat the seasonal median", "the baseline does better", "better than the baseline". Worse
claims are read first and taken out, so "does not beat the baseline" is not also read as "beat the baseline".

Known gaps: a comparison without the word baseline or the baseline's name ("the simple rule did better"); a
claim spread over two sentences ("Compare it with the seasonal median. It does better.").
"""

from __future__ import annotations

import re
from typing import Any

from chap_llm.check.parse import Explanation, text_fields

_SENTENCE_END = re.compile(r"(?<=[.!?;])\s+")


def _baseline_words(facts: dict[str, Any]) -> str:
    """A regex for how a text can name the baseline: "baseline (model)" (not "baseline years"), and its name."""
    names = [r"(?:simple\s+)?baseline(?:\s+model)?(?!\s+(?:years?|period))"]
    comparison = facts.get("baseline_comparison")
    model = comparison.get("baseline_model") if isinstance(comparison, dict) else None
    if isinstance(model, str) and model:
        short = model.split(":")[-1].split("/")[-1]  # "builtin:seasonal_median" -> "seasonal_median"
        for name in {short, short.replace("_", " ")}:
            names.append(re.escape(name))
    return r"(?:the\s+|a\s+|its\s+|this\s+)?(?:" + "|".join(names) + r")"


def _claims(sentence: str, baseline: str) -> set[str]:
    """The comparisons with the baseline a sentence makes: "better", "worse", "same"."""
    worse = [
        rf"\bworse\s+than\s+{baseline}",
        rf"\b(?:not|n't|never|fails?\s+to|failed\s+to)\s+(?:\w+\s+)?(?:beat|outperform|improve\s+on|do\s+better\s+than)\w*\s+{baseline}",
        rf"\b(?:less\s+accurate|higher\s+error)\s+than\s+{baseline}",
        rf"\bunderperform\w*\s+{baseline}",
        rf"{baseline}\s+(?:does|did|is|was|performs?|performed|forecasts?|forecasted)\s+better",
        rf"{baseline}\s+(?:beats|beat|outperforms|outperformed)\b",
        rf"{baseline}\s+(?:is|was)\s+(?:more\s+accurate|closer)",
    ]
    better = [
        rf"\b(?:better|more\s+accurate|closer)\s+than\s+{baseline}",
        rf"\b(?:beats?|beat|outperforms?|outperformed|improves?\s+on|improved\s+on)\s+{baseline}",
        rf"\b(?:lower\s+error)\s+than\s+{baseline}",
    ]
    same = [rf"\b(?:the\s+same\s+as|as\s+good\s+as|no\s+better\s+than|equal\s+to)\s+{baseline}"]
    found: set[str] = set()
    text = sentence
    for kind, patterns in (("worse", worse), ("same", same), ("better", better)):
        for pattern in patterns:
            if re.search(pattern, text, re.IGNORECASE):
                found.add(kind)
                text = re.sub(pattern, " ", text, flags=re.IGNORECASE)
    if "same" in found and "worse" in found:  # "no better than" is read as same, and only as same
        found.discard("worse")
    return found


_EXPECTED = {"better_than_baseline": "better", "same_as_baseline": "same", "worse_than_baseline": "worse"}


def check_baseline(explanation: Explanation, facts: dict[str, Any]) -> list[str]:
    """One problem per field whose comparison with the baseline disagrees with the facts."""
    comparison = facts.get("baseline_comparison")
    status = comparison.get("status") if isinstance(comparison, dict) else None
    expected = _EXPECTED.get(status) if status else None
    baseline = _baseline_words(facts)
    problems: list[str] = []
    for where, text in text_fields(explanation):
        claims = set().union(*(_claims(sentence, baseline) for sentence in _SENTENCE_END.split(text)))
        if not claims:
            continue
        if comparison is None:
            problems.append(f"{where}: compares the model with a baseline model, but the facts have no baseline comparison.")
        elif expected is None:
            problems.append(f"{where}: says how the model compares with the baseline, but the facts say it is unknown.")
        elif claims - {expected}:
            said = ", ".join(sorted(claims - {expected}))
            problems.append(f"{where}: says the model is {said} compared with the baseline; the facts say {status.replace('_', ' ')}.")
    return problems
