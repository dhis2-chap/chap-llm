"""Output check, step 2: every number in the text must come from the facts.

The prompt rules say: use only numbers that appear in the facts, quote them exactly,
never round, convert (0.833 -> 83.3 %) or compute new numbers. This checks that rule.

What it catches: a number in the text that is not among the numbers in the facts.
What it does not catch: a real number used wrongly (for example calling fn=1 a false
alarm), numbers written as words ("five"), or the sign of a number. Other checks and
the prompt rules cover those.
"""

from __future__ import annotations

import re
from decimal import Decimal
from typing import Any

from chap_llm.check.parse import Explanation, text_fields

# "1,234.5" with thousands separators, or a plain "12" / "0.833".
# Digits glued to a word or a dot ("v2", "chap_ewars_v2", "a.1") are not numbers.
# An ordinal such as "4th" or "3rd" is a position, not a value, so it is skipped.
# "75th percentile" (or "75th-percentile") is kept: it must match the threshold quantile.
_NUMBER = re.compile(r"(?<![\w.])(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)(?!\d|(?:st|nd|rd|th)\b(?![\s-]+(?i:percentile)))")

# The names of the two bands, used as labels, not as values: the team terms
# "80% band" and "50% band" (also "80% interval", "80-percent band", "the 80% and
# 50% bands"), and the percentiles each band spans ("10-90", "10th to the 90th"),
# which models still write.
_PERCENT = r"(?:80|50)\s*(?:%|-?\s*per\s*cent\b|-?\s*percent\b)"
_BAND = r"(?:prediction\s+)?(?:bands?|intervals?|ranges?)\b"
_BANDS = r"(?:prediction\s+)?(?:bands|intervals|ranges)\b"
_JOIN = r"\s*(?:,|/|and|or)\s*"
_INTERVAL_NAMES = re.compile(
    r"\b(?:10|25)(?:st|nd|rd|th)?\s*(?:[-–—/]|to(?:\s+the)?)\s*(?:90|75)(?:st|nd|rd|th)?\b"
    # both with their own %: "the 80% and the 50% bands", "80%/50% bands"
    rf"|\b{_PERCENT}{_JOIN}(?:the\s+)?{_PERCENT}[\s-]*{_BAND}"
    # one shared %, naming two bands: "80 and 50% bands". A bare number needs the
    # plural and nothing in between, so "was 80 or the 50% band" still checks the 80.
    rf"|\b(?:80|50){_JOIN}{_PERCENT}[\s-]*{_BANDS}"
    rf"|\b{_PERCENT}[\s-]*{_BAND}",
    re.IGNORECASE,
)


# "75th percentile" is the standard name of a quantile of 0.75, not a computed number.
# It is allowed only for the threshold quantile in the facts (alert_policy.quantile):
# another number that happens to be in the facts (such as 0.5) is not a percentile.
_PERCENTILE_NAME = re.compile(r"\b(\d+(?:\.\d+)?)(?:st|nd|rd|th)[\s-]+percentiles?\b", re.IGNORECASE)


def check_numbers(explanation: Explanation, facts: dict[str, Any]) -> list[str]:
    """Return one problem per number in the text that is not in the facts."""
    allowed = _numbers_in_facts(facts)
    labelled = _labelled_percents(facts)
    every_percent = set().union(*(values for _, values in labelled))
    quantile = _threshold_quantile(facts)
    headings = {f"sections.{i}.body": section.heading for i, section in enumerate(explanation.sections)}
    problems: list[str] = []
    for where, text in text_fields(explanation):
        seen: set[Decimal] = set()
        previous = ""
        for sentence in _SENTENCE_END.split(text):
            here = _percents_for(labelled, sentence, previous, headings.get(where, ""))
            previous = sentence
            # Band names first: in "25th-75th percentile" the 75th is not the quantile.
            sentence = _INTERVAL_NAMES.sub(" ", sentence)
            sentence = _PERCENTILE_NAME.sub(
                lambda m: "percentile" if Decimal(m.group(1)) / 100 == quantile else m.group(0), sentence)
            for value, token in numbers_in_text(sentence):
                if value in allowed or value in seen or value in here:
                    continue
                seen.add(value)
                problems.append(f"{where}: {_explain(token, value, allowed | every_percent)}")
    return problems


def _percents_for(labelled: list[tuple[re.Pattern[str], set[Decimal]]], *texts: str) -> set[Decimal]:
    """The computed percentages allowed in a sentence: those of the nearest label. The
    sentence's own label words win; only without any does the sentence before count,
    and then the section heading. Band names are removed first, since "80% band" is in
    almost every sentence and says nothing about which share a number is."""
    for text in texts:
        words = _INTERVAL_NAMES.sub(" ", text)
        kinds = [values for pattern, values in labelled if pattern.search(words)]
        if kinds:
            return set().union(*kinds)
    return set()


# The percentages computed by code (*_percent) count only next to what they measure
# (see _percents_for). The check compares values, not labels, so without this a share
# that equals another (sensitivity and coverage are both 0.833 in the Laos data) could
# be written under the wrong label and pass. Known limit: a sentence that names two
# labels allows both their percentages, so a swap inside one sentence ("sensitivity
# 33.2% and specificity 60%") is not caught.
_PERCENT_FIELDS = {
    "difference_percent": re.compile(
        r"\b(?:baseline|better|worse|beats?|outperform\w*|seasonal\s+median|skill)\b", re.IGNORECASE),
    "interval_coverage": re.compile(
        r"\b(?:coverage|covered|covers?|covering|held|holds?|contain\w*|calibrat\w*)\b", re.IGNORECASE),
    "sensitivity_percent": re.compile(
        r"\b(?:sensitivity|caught|detect\w*|identif\w*)\b|\bof (?:the |all )?outbreaks\b|\boutbreaks out of\b",
        re.IGNORECASE),
    "specificity_percent": re.compile(r"\b(?:specificity|false alarms?|non-outbreaks?)\b|\bwithout an outbreak\b", re.IGNORECASE),
}
_SENTENCE_END = re.compile(r"(?<=[.!?;])\s+")


def _labelled_percents(facts: dict[str, Any]) -> list[tuple[re.Pattern[str], set[Decimal]]]:
    """For each kind of percentage in the facts: the words that must be in the sentence, and the values."""
    def number(value: Any) -> bool:
        return isinstance(value, (int, float)) and not isinstance(value, bool)

    found: list[tuple[re.Pattern[str], set[Decimal]]] = []
    coverage = facts.get("interval_coverage")
    if isinstance(coverage, dict):
        values = {Decimal(str(v)) for k, v in coverage.items() if k.endswith("_percent") and number(v)}
        found.append((_PERCENT_FIELDS["interval_coverage"], values))
    comparison = facts.get("baseline_comparison")
    if isinstance(comparison, dict) and number(comparison.get("difference_percent")):
        found.append((_PERCENT_FIELDS["difference_percent"], {Decimal(str(comparison["difference_percent"]))}))
    detection = facts.get("outbreak_detection")
    if isinstance(detection, dict):
        for key in ("sensitivity_percent", "specificity_percent"):
            if number(detection.get(key)):
                found.append((_PERCENT_FIELDS[key], {Decimal(str(detection[key]))}))
    return found


def _explain(token: str, value: Decimal, allowed: set[Decimal]) -> str:
    converted_from = value / 100
    if converted_from in allowed:
        return (
            f"{token} is not in the facts. It looks like {format(converted_from, 'f')} "
            "converted (do not round, convert or compute numbers)."
        )
    return f"{token} does not appear in the facts."


def _threshold_quantile(facts: dict[str, Any]) -> Decimal | None:
    detection = facts.get("outbreak_detection")
    policy = detection.get("alert_policy") if isinstance(detection, dict) else None
    if not isinstance(policy, dict):
        return None
    quantile = policy.get("quantile")
    return Decimal(str(quantile)) if isinstance(quantile, (int, float)) and not isinstance(quantile, bool) else None


def numbers_in_text(text: str):
    text = _INTERVAL_NAMES.sub(" ", text)
    for match in _NUMBER.finditer(text):
        token = match.group(0)
        yield Decimal(token.replace(",", "")), token


def _numbers_in_facts(facts: Any) -> set[Decimal]:
    """Every number in the facts: numeric values, and digits inside text values
    (a location called "Region 12" makes 12 an allowed number)."""
    found: set[Decimal] = set()
    if isinstance(facts, bool):
        return found
    if isinstance(facts, (int, float)):
        found.add(Decimal(str(facts)))
    elif isinstance(facts, str):
        found.update(value for value, _ in numbers_in_text(facts))
    elif isinstance(facts, dict):
        for key, value in facts.items():  # keys are field names, not values
            if not str(key).endswith("_percent"):  # allowed only next to coverage words
                found |= _numbers_in_facts(value)
    elif isinstance(facts, (list, tuple)):
        for value in facts:
            found |= _numbers_in_facts(value)
    return found
