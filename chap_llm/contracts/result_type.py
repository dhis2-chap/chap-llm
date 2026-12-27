from __future__ import annotations

from collections.abc import Mapping
from typing import Literal, TypeVar, get_args

# The kind of Chap result being explained. "signal" is not built yet (only its contract).
# This is the single place the value is defined.
ResultType = Literal["evaluation", "xai", "signal"]

RESULT_TYPES: tuple[str, ...] = get_args(ResultType)

T = TypeVar("T")


def validate_result_type(result_type: str) -> ResultType:
    """Result type is always set by the caller, never inferred. Fail loudly."""
    if result_type not in RESULT_TYPES:
        raise ValueError(f"Unknown result type {result_type!r}. Expected one of {RESULT_TYPES}.")
    return result_type  # type: ignore[return-value]


def for_result_type(registry: Mapping[str, T], result_type: str, what: str) -> T:
    """The entry for this result type in a registry (prompts, check steps, caveats, ...).

    An unknown result type raises ValueError. A known one with no entry yet raises
    NotImplementedError, so asking for a result type that is not built fails clearly.
    """
    rt = validate_result_type(result_type)
    if rt not in registry:
        raise NotImplementedError(f"The {rt!r} result type is not built yet: it has no {what}.")
    return registry[rt]
