from __future__ import annotations

from typing import Literal, get_args

from chap_llm.contracts.result_type import for_result_type

# "district_health_officer" is the spelling used throughout ARCHITECTURE.md,
# README.md and the prompt filenames. This is the single place the value is defined.
Audience = Literal["epidemiologist", "district_health_officer", "decision_maker"]

AUDIENCES: tuple[str, ...] = get_args(Audience)

# The section headings each audience's reply must have, in this order, per result type.
# The prompts tell the model to use them, and the output check rejects any other headings.
# The decision_maker reply has no sections, only a summary. Code adds the caveats.
# A result type with no entry here is not built yet.
SECTION_HEADINGS: dict[str, dict[str, tuple[str, ...]]] = {
    "evaluation": {
        "epidemiologist": ("Accuracy", "Calibration", "Band coverage", "Outbreak detection"),
        "district_health_officer": ("Signal reliability", "Limitations"),
        "decision_maker": (),
    },
    # One forecast's LIME explanation. The decision maker gets the drivers, how far to
    # trust them and the not-causal point in the summary; code adds the caveats.
    "xai": {
        "epidemiologist": ("What drove this forecast", "How sure we can be", "What this does not show"),
        "district_health_officer": ("What drove this forecast", "How sure we can be"),
        "decision_maker": (),
    },
    # One forecast judged against a signal policy. For the decision maker, code states how
    # the threshold was set, as a caveat.
    "signal": {
        "epidemiologist": ("Signal decision", "How the threshold was set", "What this does not show"),
        "district_health_officer": ("What the forecast shows", "How the threshold was set"),
        "decision_maker": (),
    },
}


def validate_audience(audience: str) -> Audience:
    """Audience is always set by the caller, never inferred. Fail loudly."""
    if audience not in AUDIENCES:
        raise ValueError(f"Unknown audience {audience!r}. Expected one of {AUDIENCES}.")
    return audience  # type: ignore[return-value]


def section_headings(audience: str, result_type: str = "evaluation") -> tuple[str, ...]:
    """The headings the reply must have for this audience and result type, in order.

    Raises ValueError for an unknown audience or result type, and NotImplementedError
    for a result type that is not built yet.
    """
    aud = validate_audience(audience)
    return for_result_type(SECTION_HEADINGS, result_type, "section headings")[aud]
