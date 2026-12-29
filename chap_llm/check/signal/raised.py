"""Output check, signal step "signal": whether a signal was raised, and at which level.

The reply must say in readable words what the facts say: a signal was raised, none was, or it
could not be judged. It must not say one of the other two anywhere. A reply whose words cannot
be read is rejected too: this is the one thing the reader must not get wrong.

Levels: a signal may be tied only to the level it carries, a level is called reached only when
it was, and a level name that is not in the facts is rejected. With a signal at a level, the
reply must name that level.

Not read as a statement: a condition or a rule ("the chance needed to raise a signal", "a
signal is raised when ...", "whether a signal was raised").
"""

from __future__ import annotations

import re
from typing import Any, Optional

from chap_llm.check.parse import Explanation
from chap_llm.check.signal.period import sentences_without_dates
from chap_llm.check.signal.text import LEVEL, NEGATION, Facts, says_what_the_chance_is_of, statement_end, statement_start

# "signal policy", "signal threshold" and "signal decision" are not a signal
_SIGNAL = r"\b(?:signals?|alarms?|alerts?)\b(?!\s+(?:polic|threshold|level|decision|judge?ment|assessment))"
_CLAIM = re.compile(
    # "a signal for PLACE was just raised"
    rf"{_SIGNAL}(?:(?!\bsignals?\b)[^.;:]){{0,90}}?\b(?:raised|issued|triggered|generated|given|sent|activated|produced|warranted)\b"
    # "raises a signal", "led to a clear signal", "enough for a signal"
    r"|\b(?:rais(?:e[sd]?|ing)|issue[sd]?|issuing|trigger(?:s|ed|ing)?|generat(?:e[sd]?|ing)|produc(?:e[sd]?|ing)|giv(?:es?|en|ing)|"
    rf"gave|sen[dt]s?|receiv(?:es?|ed)|has|had|gets?|got|shows?|activat(?:e[sd]?|ing)|le(?:d|ads?) to|qualif(?:y|ies|ied) (?:as|for)|counts? as|result(?:s|ed) in|enough for)\s+(?:(?!and\b|or\b)\w+\s+){{0,3}}?{_SIGNAL}"
    # "there is a signal", "no signal"
    rf"|\bthere (?:is|was|were|are)(?:n't)?\s+(?:(?!no\b)\w+\s+){{0,3}}?{_SIGNAL}"
    rf"|\bno\s+(?:\w+\s+)?{_SIGNAL}"
    # "the signal criterion was met", "a warning has been issued", "this signal"
    r"|\bsignal(?: policy(?:'s)?)? (?:criteri\w+|conditions?|requirements?|rules?)\b[^.;:,]{0,30}?\b(?:met|satisfied|fulfilled|reached)\b"
    r"|\bwarnings?\s+(?:is|was|were|are|has been|have been)\s+(?:not\s+)?(?:issued|raised|triggered|given|sent|in place)\b"
    r"|\b(?:issued|raised|triggered|sent)\s+a\s+(?:\w+\s+)?warning\b|\bthis signal\b",
    re.IGNORECASE,
)
# A rule or a condition before the claim: "the chance needed to raise a signal", "whether a signal ..."
_CONDITION = re.compile(
    r"\b(?:need(?:ed|s)?|requir\w+|necessary|must|has to|have to|would|could|can|should|may|might|if|whether|when|once|unless|"
    r"until|before|limit|minimum|mark|for(?=\s*$)|for raising)\b", re.IGNORECASE)
_MODAL = re.compile(r"\b(?:would|could|can|should|must|may|might|to be)\b", re.IGNORECASE)
_RULE_AFTER = re.compile(r"\s*(?:only\s+)?(?:when|if|once|whenever|unless|where)\b", re.IGNORECASE)
# "was nearly raised": it was not
_ALMOST = re.compile(r"\b(?:nearly|almost)\b|\b(?:short of|shy of|close to) (?=rais)|\bmissed\b|\b(?:close|closer|closest|far) (?:to|from) being\b", re.IGNORECASE)
_ENOUGH = re.compile(r"\b(?:enough|sufficient) (?:to|for)\b", re.IGNORECASE)
# "this is not the same as no signal", "that does not mean that no signal was raised"
_NOT_SAME = re.compile(r"\b(?:not|rather than|differ\w*|unlike|instead of)\b[^,;.]*$|n't\b[^,;.]*$", re.IGNORECASE)

# "could not be judged"; "cannot say" and "unknown whether" count only when said of a signal
_NOT_JUDGED = re.compile(
    r"(?:\b(?:no|not|cannot|unable|impossible|never|neither)\b|n't\b)(?:\s+\w+){0,4}?\s+"
    r"(?:(?:judged?|assess(?:ed)?|determined?|decided?|evaluated?|computed?|calculated?|established?|worked out)|(?P<weak>known|say|tell))\b"
    r"|\bno (?:signal )?(?:decision|judge?ment|assessment)\b[^.;,]{0,15}?\b(?:possible|made|given|reached)\b"
    r"|\b(?P<weak2>(?:unknown|unclear) (?:if|whether)|no judge?ment)\b", re.IGNORECASE)
_ABOUT_SIGNAL = re.compile(r"\b(?:signals?|forecast|chance|levels?|threshold|it|this|PLACE|result)\b", re.IGNORECASE)

_STATE = r"(?:is|was|were|are|has been|have been|had been|been|being)"
_REACHED = r"(?:reached|meets?|met|raised|triggered|activated|passed|exceeded|crossed)"
_A_LEVEL = r"\b(LEVELX[A-Z])\b(?:\s+(?:level|signal|stage|one))?(?:\s*,[^,.;]{0,60},|\s*\([^)]*\))?\s+"
_LEVEL_CLAIM = re.compile(
    rf"{_A_LEVEL}(?:{_STATE}|did)(?:\s+(?:also|therefore|still))?\s*(?:not\b|n't\b)"
    rf"|{_A_LEVEL}(?:{_STATE}|did)(?:\s+\w+){{0,3}}?\s+(?:{_REACHED}|missed|also|too|as well)\b"
    rf"|\b(?:{_REACHED}|reach(?:es|ing)?)\s+(?:the\s+)?(LEVELX[A-Z])\b", re.IGNORECASE)
_AT_LEVEL = re.compile(r"(?:\s+\w+){0,3}?\s+(?:at|for|on)\s+(?:the\s+)?(LEVELX[A-Z])\b", re.IGNORECASE)
_TWO_LEVELS = re.compile(
    rf"(?:\bneither\s+)?(?:\bthe\s+)?{_A_LEVEL}(?:and|or|nor)\s+(?:the\s+)?(LEVELX[A-Z])\b(?:\s+levels?)?\s+{_STATE}(?:\s+\w+){{0,2}}?\s+{_REACHED}\b",
    re.IGNORECASE)
_EVERY_LEVEL = re.compile(
    rf"\b(both|all|every|each|neither|no|none)\b(?:\s+(?:of\s+)?(?:the\s+)?(?:\d+\s+)?(?:signal\s+)?levels?)?\s+{_STATE}(?:\s+\w+){{0,2}}?\s+{_REACHED}\b",
    re.IGNORECASE)
_ANY_LEVEL = re.compile(rf"\b(?:one|some|another|lower|higher|closest|first|next|other) (?:of the )?levels?\s+{_STATE}\s+(?!not\b)(?:\w+\s+)?{_REACHED}\b", re.IGNORECASE)
_AT_ALL_LEVELS = re.compile(rf"\b{_REACHED}\s+(?:\w+\s+){{0,3}}?at (?:both|all|every|each)\s+(?:\w+\s+)?levels?\b", re.IGNORECASE)
_SIGNAL_AT = re.compile(
    rf"{_SIGNAL}[^.;:]{{0,60}}?\b(?:at|of|on|to|for|carries|reach\w*)\s+(?:the\s+)?(LEVELX[A-Z])\b|\b(LEVELX[A-Z])(?:[- ]level)?\s+signal\b"
    # "at the action level the forecast raised a signal", "PLACE is at the action level"
    rf"|\bat\s+(?:the\s+)?(LEVELX[A-Z])\b[^.;:]{{0,60}}?\brais(?:ed|es)\s+(?:\w+\s+){{0,2}}?{_SIGNAL}"
    r"|\b(?:forecast|PLACE|district|which|signal level|level reached)\s+(?:is|was|stands|stays|remains)\s+(?:(?:at|on|in|the|now|currently)\s+)*(LEVELX[A-Z])\b", re.IGNORECASE)
# "the severe level", "level called severe", "level 3", "the signal is severe"
_SEVERITY = r"severe|critical|serious|mild|moderate|major|minor|highest|lowest"
_LEVEL_NAMED = re.compile(
    r"\b([A-Za-z-]+)[ -](?=levels?\b)|\blevels?\s+(?:(?:called|named)\s+)?[\"'“]([A-Za-z -]+)[\"'”]|\blevels?\s+(\d+)"
    rf"|\bsignals?\s+(?:is|was)\s+(?:\w+\s+)?({_SEVERITY})\b|\b({_SEVERITY})\s+signal\b", re.IGNORECASE)
_ORDINARY = set("""a an the this that these those its of at one each every any no neither other both all which same signal needed
required necessary only single another closest higher lower first next remaining and or in to by on for with not reached judged it chance probability outbreak normal usual
policy what per whichever such certain given national district local is was""".split())

_WORDS = {True: "a signal was raised", False: "no signal was raised", None: "it could not be judged"}


def check_signal(explanation: Explanation, facts: dict[str, Any]) -> list[str]:
    signal = Facts.read(facts)
    said: set[Optional[bool]] = set()
    problems: list[str] = []
    level_named = signal.signal_level is None
    for sentence in sentences_without_dates(explanation, signal):
        text = sentence.text
        level_named = level_named or signal.signal_level in text
        said |= set(_claims(text, signal))
        if any(_says_not_judged(text, match, signal) for match in _NOT_JUDGED.finditer(text)):
            said.add(None)
        problems += [f"{sentence.where}: {problem}" for problem in _wrong_levels(text, signal)]
    for claim in said - {signal.raised}:
        problems.append(f"The reply says that {_WORDS[claim]}, but the facts say that {_WORDS[signal.raised]}.")
    if signal.raised not in said:
        problems.append(f"The reply does not say in clear words that {_WORDS[signal.raised]}.")
    if not level_named:
        problems.append("The reply does not name the level of the signal.")
    return list(dict.fromkeys(problems))


def _claims(text: str, signal: Facts):
    """True for "a signal was raised", False for "no signal was raised"."""
    for match in _CLAIM.finditer(text):
        said, before = match.group(), text[statement_start(text, match.start()):match.start()]
        if _RULE_AFTER.match(text[match.end():]):
            continue
        no_signal = re.match(r"no\s", said, re.IGNORECASE)
        if no_signal and _NOT_SAME.search(before):
            continue
        denied = _denied(before + said)
        at_level = _AT_LEVEL.match(text[match.end():])
        if denied and signal.raised and at_level and signal.levels[at_level[1].upper()].reached is False:
            continue  # "no signal was raised at the action level", with one at a lower level
        to_raise = re.search(r"\bto (?:be )?$", before, re.IGNORECASE)
        condition = _CONDITION.search(before) or _MODAL.search(said) or (to_raise and not denied)
        if _ENOUGH.search(before + said) or not condition:
            yield not denied


def _denied(statement: str) -> bool:
    return bool(NEGATION.search(statement) or _ALMOST.search(statement))


def _says_not_judged(text: str, match: re.Match[str], signal: Facts) -> bool:
    """Whether these words say that the signal could not be judged."""
    start, end = statement_start(text, match.start()), statement_end(text, match.end())
    statement, after = text[start:end], text[match.end():end]
    if match["weak"] or match["weak2"]:  # "cannot say whether there is a signal", not "... an outbreak"
        return bool(re.search(r"\bsignals?\b", after, re.IGNORECASE))
    if re.search(r"\b(?:outbreak|cases)\b(?! threshold)", after, re.IGNORECASE):
        return False
    named = [signal.levels[word] for word in LEVEL.findall(statement) if word in signal.levels]
    if named:  # "the action level could not be judged" is about that level only
        return any(level.reached is not None for level in named)
    if signal.raised is not None:  # the caveat level_not_judged: another level has no threshold
        in_sentence = [signal.levels[word] for word in LEVEL.findall(text) if word in signal.levels]
        if any(level.reached is None for level in in_sentence) or (
                signal.level_not_judged and re.search(r"\b(?:another|other|one)\b", statement, re.IGNORECASE)):
            return False
    return bool(_ABOUT_SIGNAL.search(statement))


def _wrong_levels(text: str, signal: Facts):
    for match in _LEVEL_NAMED.finditer(text):
        name = next(group for group in match.groups() if group)
        if name.lower() not in _ORDINARY and not LEVEL.search(name.upper()):
            yield "a level of the signal policy is named that is not in the facts."
    for match in _LEVEL_CLAIM.finditer(text):
        if says_what_the_chance_is_of(text, match):
            continue
        level = signal.levels[next(group for group in match.groups() if group).upper()]
        start = statement_start(text, match.start())
        before = text[start:match.start()]
        if _CONDITION.search(before) or _NOT_JUDGED.search(text[start:statement_end(text, match.end())]):
            continue
        if level.reached is not (not _denied(before + match.group())):
            yield "a level is called reached or not reached, against the facts."
    for match in _TWO_LEVELS.finditer(text):
        want = not _denied(match.group())
        if any(signal.levels[word.upper()].reached is not want for word in match.groups()):
            yield "a level is called reached or not reached, against the facts."
    for match in _EVERY_LEVEL.finditer(text):
        want = match[1].lower() in ("both", "all", "every", "each") and not NEGATION.search(match.group())
        unknown = signal.raised if not want else not signal.every_level
        if unknown or any(level.reached is not want for level in signal.levels.values()):
            yield "all or none of the levels are called reached, against the facts."
    if _ANY_LEVEL.search(text) and not signal.raised:
        yield "a level is called reached, but none was."
    if _AT_ALL_LEVELS.search(text) and not (signal.every_level and all(level.reached for level in signal.levels.values())):
        yield "all of the levels are called reached, against the facts."
    for match in _SIGNAL_AT.finditer(text):
        before = text[statement_start(text, match.start()):match.start()]
        if _CONDITION.search(before) or _denied(before + match.group()):
            continue
        if next(group for group in match.groups() if group).upper() != signal.signal_level:
            yield "the signal is tied to a level it does not carry."
