"""Shared by the check tests."""

from chap_llm.contracts.audience import SECTION_HEADINGS


def epidemiologist_sections(body: str) -> list[dict]:
    """The four epidemiologist sections. The text under test goes in the first one
    (sections.0.body); the others hold filler."""
    first, *rest = SECTION_HEADINGS["evaluation"]["epidemiologist"]
    return [{"heading": first, "body": body}] + [{"heading": h, "body": "Fine."} for h in rest]
