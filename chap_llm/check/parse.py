"""Output check, step 1: is the reply valid JSON in the agreed shape?

Strict on purpose. The only clean-up is removing a code fence that wraps the whole
reply. Broken syntax (a missing bracket, a trailing comma) is never repaired: guessing
at the structure of a health explanation could silently change its meaning.

On failure the result says why. Problem messages never contain the reply text, because
the reply holds location names and metrics.
"""

from __future__ import annotations

import json
import re
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

from chap_llm.contracts.audience import section_headings, validate_audience
from chap_llm.facts.caveats import Caveat

NonEmptyText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]

# A reply that is nothing but one fenced block: ```json ... ``` (or ``` ... ```).
_WHOLE_REPLY_FENCE = re.compile(r"\A\s*```(?:json)?[ \t]*\n(.*?)\n?```\s*\Z", re.DOTALL)


class Section(BaseModel):
    model_config = ConfigDict(extra="forbid")  # extra keys would escape every other check

    heading: NonEmptyText
    body: NonEmptyText


class Explanation(BaseModel):
    """The JSON structure the system prompts ask the LLM for. The caveats are not part of it: code writes them."""

    model_config = ConfigDict(extra="forbid")  # extra keys would escape every other check

    summary: NonEmptyText
    sections: list[Section]


class CheckResult(BaseModel):
    status: Literal["ok", "failed"]
    explanation: Explanation | None = None  # set only when status is "ok"
    caveats: list[Caveat] = Field(default_factory=list)  # written by code, set only when status is "ok"
    problems: list[str] = Field(default_factory=list)  # why it failed; empty when ok
    # The check steps that found a problem, in check order, each once. Evaluation: "parse",
    # "numbers", "counts", "statuses", "names", "policy", "baseline". XAI: "parse", "numbers",
    # "raw_names", "statuses", "names", "drivers", "directions", "causal",
    # "certainty". Signal: "parse", "numbers", "statuses", "names", "place_and_period",
    # "signal", "margin", "certainty", "threshold_rule", "caveats", "additions". For
    # counting (the eval harness) without reading the messages.
    failed_steps: list[str] = Field(default_factory=list)
    # Kept for debugging. It holds location names, so it is left out of repr and model_dump.
    raw_reply: str = Field(repr=False, exclude=True)


def text_fields(explanation: Explanation):
    """(where, text) for the summary and every section heading and body, for the check steps."""
    yield "summary", explanation.summary
    for i, section in enumerate(explanation.sections):
        yield f"sections.{i}.heading", section.heading
        yield f"sections.{i}.body", section.body


def parse_reply(reply: str, audience: str, *, result_type: str = "evaluation") -> CheckResult:
    """Parse the LLM reply and check its shape for the given audience and result type."""
    aud = validate_audience(audience)
    expected = section_headings(aud, result_type)
    problems: list[str] = []

    data = _parse_json(reply, problems)
    if isinstance(data, dict) and not expected:
        # An audience without sections (the decision maker) may leave the key out:
        # its reply schema has only a summary (chap_llm/check/schema.py).
        data.setdefault("sections", [])
    explanation = _validate_shape(data, problems) if not problems else None
    if explanation is not None:
        problems.extend(_check_headings(explanation, aud, expected))

    if problems:
        return CheckResult(status="failed", problems=problems, failed_steps=["parse"], raw_reply=reply)
    return CheckResult(status="ok", explanation=explanation, raw_reply=reply)


def _check_headings(explanation: Explanation, aud: str, expected: tuple[str, ...]) -> list[str]:
    """The sections must have exactly the expected headings for this audience, in order.

    The problem names the expected headings, not the ones found (reply text is never quoted).
    """
    found = tuple(section.heading for section in explanation.sections)
    if found == expected:
        return []
    if not expected:
        return [f"sections: the {aud} reply must have an empty sections list"]
    return [f"sections: the {aud} reply must have exactly these headings, in this order: {', '.join(expected)}."]


def _parse_json(reply: str, problems: list[str]):
    text = reply
    fenced = _WHOLE_REPLY_FENCE.match(reply)
    if fenced:
        text = fenced.group(1)
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        problems.append(f"The reply is not valid JSON: {exc.msg} (line {exc.lineno}, column {exc.colno}).")
        return None
    except RecursionError:
        problems.append("The reply is not valid JSON: it is nested too deeply.")
        return None
    except ValueError:  # for example an integer with more than 4300 digits
        problems.append("The reply is not valid JSON: a number in it is too long.")
        return None


def _validate_shape(data, problems: list[str]) -> Explanation | None:
    if not isinstance(data, dict):
        problems.append(f"The reply must be a JSON object, not {type(data).__name__}.")
        return None
    try:
        return Explanation.model_validate(data)
    except ValidationError as exc:
        # Use only the field path and a generic message, never the input value.
        for error in exc.errors():
            if error["type"] == "extra_forbidden":
                # The last part of the path is a key the model wrote: it is not repeated.
                path = ".".join(str(part) for part in error["loc"][:-1]) or "reply"
                problems.append(f"{path}: unexpected key.")
                continue
            path = ".".join(str(part) for part in error["loc"])
            problems.append(f"{path}: {error['msg']}")
        return None
