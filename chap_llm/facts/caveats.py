"""The caveat sentences: written by code, not by the LLM.

The facts layer lists the caveat codes that apply (``facts["caveats"]``). This module
turns each code into one fixed sentence for the audience. The LLM does not write
caveats, so none can be dropped or reworded, and the same code gives the same text
every time.

A sentence can hold something the LLM must not be told, such as that a threshold is 0 cases.
Its code then goes in ``facts["caveats_code_only"]`` (``CODE_ONLY_KEY``). The reader gets the
sentence like any other, but ``facts_for_llm`` leaves the key out of the prompt.

Each result type has its own module, ``<result type>/caveats.py``, with:
- ``CAVEAT_TEXTS``: caveat code -> audience -> sentence;
- ``caveat_sentences(codes, audience, facts)``: the ``(code, sentence)`` pairs for codes
  and an audience that are already validated. It reads anything else it needs (for
  evaluation, the signal policy) from ``facts`` itself, so this module stays shared.
Register the module in ``CAVEAT_MODULES`` with one line. The tests in
``tests/facts/test_caveats.py`` check every registered module.
"""

from __future__ import annotations

from types import ModuleType
from typing import Any

from pydantic import BaseModel

from chap_llm.contracts.audience import validate_audience
from chap_llm.contracts.result_type import ResultType, for_result_type
from chap_llm.facts.evaluation import caveats as evaluation_caveats
from chap_llm.facts.signal import caveats as signal_caveats
from chap_llm.facts.xai import caveats as xai_caveats

# Result type -> its caveats module. A result type with no entry is not built yet.
CAVEAT_MODULES: dict[ResultType, ModuleType] = {
    "evaluation": evaluation_caveats,
    "xai": xai_caveats,
    "signal": signal_caveats,
}

# The evaluation names, under the names other code already imports.
CAVEAT_TEXTS = evaluation_caveats.CAVEAT_TEXTS
POLICY_STATED_BY_CODE = evaluation_caveats.POLICY_STATED_BY_CODE
ALERT_POLICY_CODE = evaluation_caveats.ALERT_POLICY_CODE


# The facts key for caveat codes whose sentence the reader gets, but the LLM never sees.
CODE_ONLY_KEY = "caveats_code_only"


class Caveat(BaseModel):
    """One limitation, as returned to the caller: the code and its sentence."""

    code: str
    text: str


def _caveats_module(result_type: str) -> ModuleType:
    """The caveats module for this result type. NotImplementedError if it is not built yet."""
    return for_result_type(CAVEAT_MODULES, result_type, "caveat sentences")


def validate_caveat_codes(codes: Any, result_type: str = "evaluation") -> list[str]:
    """Return the codes if they are a list of known caveat codes, else raise ValueError.

    The facts layer always gives a list of known codes, so anything else is a bug. The
    prompt builder calls this, so a bad code stops the run before the LLM call.
    """
    texts = _caveats_module(result_type).CAVEAT_TEXTS
    if not isinstance(codes, (list, tuple)) or not all(isinstance(code, str) for code in codes):
        raise ValueError("facts['caveats'] must be a list of caveat codes (strings).")
    for code in codes:
        if code not in texts:
            raise ValueError(f"No caveat sentence for the code {code!r}. Add it to CAVEAT_TEXTS.")
    return list(codes)


def all_caveat_codes(facts: dict[str, Any], result_type: str = "evaluation") -> list[str]:
    """Every caveat code in the facts, the ones the LLM does not see last. Raises ValueError for bad codes."""
    return [
        code
        for key in ("caveats", CODE_ONLY_KEY)
        for code in validate_caveat_codes(facts.get(key, []), result_type)
    ]


def facts_for_llm(facts: dict[str, Any]) -> dict[str, Any]:
    """The facts as any LLM may see them: without the caveat codes that are for code only."""
    return {key: value for key, value in facts.items() if key != CODE_ONLY_KEY}


def build_caveats(
    codes: Any,
    audience: str,
    facts: dict[str, Any] | None = None,
    *,
    result_type: str = "evaluation",
) -> list[Caveat]:
    """The sentences for these codes, in the same order, for this audience and result type.

    For evaluation, an audience in ``POLICY_STATED_BY_CODE`` first gets a sentence about
    how outbreaks were defined (code ``alert_policy``), built from the signal policy in
    ``facts``, and ``short_baseline`` is left out because that sentence already gives the years.
    Raises ValueError for an unknown audience or bad codes: a caveat must never be
    dropped silently. Raises NotImplementedError for a result type that is not built yet.
    """
    aud = validate_audience(audience)
    codes = validate_caveat_codes(codes, result_type)
    sentences = _caveats_module(result_type).caveat_sentences(codes, aud, facts or {})
    return [Caveat(code=code, text=text) for code, text in sentences]
