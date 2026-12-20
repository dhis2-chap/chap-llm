"""The JSON Schema of the reply, sent to the LLM server so it can only return JSON that fits.

It matches the shape that ``parse_reply`` checks (``Explanation``), and only uses what
both Ollama-style grammar servers and Claude's structured outputs accept: objects with
all keys required, no extra keys, strings, arrays and an enum for the headings. No
length limits and no "exactly N items": the check still enforces the headings and
their order.

The decision maker must return no sections, and without count limits the schema cannot
say "an empty list". So its schema has only ``summary``, and ``parse_reply`` reads a
missing ``sections`` as an empty list for that audience.
"""

from __future__ import annotations

from chap_llm.contracts.audience import section_headings


def explanation_json_schema(audience: str, *, result_type: str = "evaluation") -> dict:
    """JSON Schema for ``{"summary", "sections": [{"heading", "body"}]}``. No caveats: code writes them."""
    headings = list(section_headings(audience, result_type))
    if not headings:  # the decision maker: no sections at all
        return {
            "type": "object",
            "properties": {"summary": {"type": "string"}},
            "required": ["summary"],
            "additionalProperties": False,
        }
    heading = {"type": "string", "enum": headings}
    section = {
        "type": "object",
        "properties": {"heading": heading, "body": {"type": "string"}},
        "required": ["heading", "body"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {
            "summary": {"type": "string"},
            "sections": {"type": "array", "items": section},
        },
        "required": ["summary", "sections"],
        "additionalProperties": False,
    }
