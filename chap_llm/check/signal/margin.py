"""Output check, signal step "margin": which side of the chance needed, and how close.

Rejects a chance called above, at or below the chance needed against the facts, and a word for
the distance that contradicts ``margin``: "narrowly" or "close to" when it was clear, "well
above", "clearly" or "far from" when it was just. When nothing was judged, any of these is
rejected. The reply does not have to say how close it was: the caveat ``near_limit`` does.

"Above the outbreak threshold" is about cases, so it is not read, unless the chance itself is said
to be above it ("the chance is above the threshold"): then the reader takes it for the chance needed.

The prompt asks for "the result is uncertain" when the margin is "just", so a clear result may not
be called uncertain, nor a close one certain.
"""

from __future__ import annotations

import re
from typing import Any

from chap_llm.check.parse import Explanation
from chap_llm.check.signal.period import sentences_without_dates
from chap_llm.check.signal.text import (
    LEVEL, NEGATION, Facts, Sentence, level_at, says_what_the_chance_is_of, statement_end, statement_start,
)

# "cases go above the outbreak threshold", "more than normal": about cases
_ABOUT_CASES = re.compile(
    r"\b(?P<side>above|over|exceed\w*|pass\w*|cross\w*|surpass\w*|reach\w*|higher than|more than|greater than|below|under)\s+"
    r"(?:the\s+|this\s+|that\s+|its\s+|an?\s+)?(?:(?:outbreak\s+)?threshold(?!\s+(?:of\s+)?(?:\d|needed|required))|"
    r"(?:what is\s+)?(?:normal|usual|expected)|(?:past\s+)?\d+(?:\.\d+)?\s*(?:past\s+)?(?:years?|months?|weeks?|periods?|standard)|the (?:mean|average))\b"
    r"|\bstandard deviations? (?:above|over)\b", re.IGNORECASE)

# "the chance (of 72%) is above the threshold", "a 72% chance, above the threshold"
_CHANCE_IS = re.compile(
    r"\b(?:chance|probability|likelihood)(?:\s+of\s+\d+(?:\.\d+)?%|\s*\(\d+(?:\.\d+)?%\))?"
    r"(?:,\s*(?:which\s+(?:is|was)\s+)?|\s+(?:(?:is|was|has|had|did|does|remains?|stays?|stayed|falls?|fell|comes?|came|goes|went)\s+)?)(?:(?:not|also|clearly|well|just|only|far|slightly)\s+)*$", re.IGNORECASE)
# "the chance was sufficient", "the chance is too low"
_VERDICT = re.compile(
    r"\b(?:chance|probability|likelihood)\b(?!\s+(?:needed|required))[^.;,]{0,40}?\b(?:is|was)\s+(?P<not>not\s+)?(?:(?:also|therefore|just|only|clearly|much|far|more than)\s+)*"
    r"(?:(?P<enough>sufficient|enough|adequate)|(?P<short>insufficient|inadequate|too (?:low|small)))\b", re.IGNORECASE)

_ABOVE = r"(?:above|beyond|over|exceed\w*|surpass\w*|pass(?:ed|es|ing)?|cross(?:ed|es|ing)?|higher than|greater than|larger than|more than|cleared|top(?:s|ped))"
_AT = r"(?:high enough|enough (?:for|to raise|to reach|to trigger)|sufficient (?:for|to)|reach(?:ed|es|ing)?|met|meets?|meeting|satisf(?:y|ies|ied)|fulfil(?:s|led)?|equal(?:s|led|ed)?|exactly|at least)"
_BELOW = r"(?:below|under|beneath|short of|shy of|less than|lower than|smaller than|trail(?:s|ed)?|miss(?:ed|es|ing)?)"
_SIDE = re.compile(rf"\b(?:(?P<above>{_ABOVE})|(?P<at>{_AT})|(?P<below>{_BELOW}))\b", re.IGNORECASE)
_NEEDED = re.compile(r"\b(?:need(?:ed)?|requir(?:ed|ement)|necessary|minimum|limit|cut-?off|signal threshold|signal level)\b", re.IGNORECASE)
_PERCENT = re.compile(r"(\d+(?:\.\d+)?)%")
_CONDITION = re.compile(
    r"\b(?:must|needs? to|has to|have to|had to|when|if|would|should|whether|until|unless|once|could|may|might)\b|\bto\s*$", re.IGNORECASE)
_RULE_AFTER = re.compile(r"\s*(?:only\s+)?(?:when|if|once|by default)\b", re.IGNORECASE)

_CLOSE_WORD = r"(?:just|narrowly|barely|slightly|marginally|a little|a bit|almost|nearly|closely)"
_FAR_WORD = r"(?:clearly|well|far|comfortably|easily|substantially|significantly|considerably|much|greatly|strongly|decisively|markedly|way|a long way)"
_CLEAR_RESULT = r"(?:clear(?!\s+that)|firm|robust|strong|solid|decisive|unambiguous|convincing)"
# after "it is clear that the chance ...": "only just missed", "is uncertain", before any word for the side
_THEN_CLOSE = (r"(?:\s+(?!(?:but|and|yet|though|although|while|not|below|above|under|over|reached|high|enough)\b)[\w(%)]+){0,6}?"
               rf"\s+(?:{_CLOSE_WORD}|only|close|uncertain|not (?:\w+ )?certain)\b")
_RESULT = (rf"(?:{_ABOVE}|{_AT}|{_BELOW}|raise[ds]?|raising|triggered|enough|short|fell|falls|no signal|"
           r"not (?:reach(?:ed)?|met|enough|raised))\b")
_CLOSE = re.compile(
    rf"\b{_CLOSE_WORD}\s+(?:\w+\s+){{0,2}}?{_RESULT}|\b(?<!how )(?:close|near)\s+to\s+(?:the|being|raising|reaching|what)\b"
    r"|\bclose call\b|\bnear miss\b|\bon the edge\b|\bborderline\b|\b(?:was|is|were|are|very|quite) (?:not )?(?:very |quite |so )?close\b"
    r"|\b(?:tight|narrow|marginal) (?:result|call|outcome|decision)\b|\b(?:is|was) (?:\w+ )?marginal\b|\bnarrowly (?:avoided|escaped)\b"
    r"|\b(?:gone|went) the other way\b"
    r"|\b(?:small|narrow|slim|thin|slight|tight) (?:margin|gap|difference)\b|\bnear the (?:limit|chance)\b", re.IGNORECASE)
_FAR = re.compile(
    rf"\b{_FAR_WORD}\s+(?:\w+\s+){{0,2}}?{_RESULT}|\b(?:far|well|long way) (?:away )?from\b|\bnowhere near\b|\bfar apart\b"
    r"|\b(?:raised|reached|exceeded|passed) (?:clearly|easily|comfortably)\b|\broom to spare\b"
    # "a clear result", "the result is firm"
    rf"|\b{_CLEAR_RESULT}\s+(?:signal|result|warning|outcome|answer|decision)\b"
    rf"|\b(?:signal|result|warning|outcome|answer|decision)\s+(?:is|was)\s+(?:(?:very|quite|therefore|also)\s+)?{_CLEAR_RESULT}\b"
    # "it is clear that the chance stayed below", "clearly shows the chance was not high enough"
    rf"|\b(?:clear that (?:the|this)|clearly (?:show(?:s|ed|n|ing)?|indicat(?:es?|ed|ing))\s+(?:that\s+)?(?:the|a)) (?:chance|result)\b(?!{_THEN_CLOSE})"
    r"|\b(?:wide|large|good|huge|solid|big|clear|comfortable|considerable|substantial|significant) (?:margin|gap|difference)\b", re.IGNORECASE)
_THE_RESULT = r"\b(?:result|outcome|decision|answer)\s+(?:is|was|remains?)\s+(?:(?:therefore|also|still|very|quite|somewhat|rather|however)\s+)*"
_UNCERTAIN = re.compile(
    rf"{_THE_RESULT}(?:uncertain|not (?:\w+ )?certain)\b|\buncertain (?:result|outcome|decision|answer)\b|\bgone either way\b", re.IGNORECASE)
_CERTAIN = re.compile(
    rf"{_THE_RESULT}(?:completely |absolutely )?certain\b|\b(?:no|little|without(?: any)?) uncertainty\b(?! (?:about|over) (?:an? |the )?outbreak)", re.IGNORECASE)
_NOT_BEFORE = re.compile(r"(?:\bnot|n't)\s+(?:very |so |that |come |particularly |an? )*$", re.IGNORECASE)
_NOT_CLOSE = re.compile(r"\bnot\s+(?:very |so |that )?(?:close|clear|firm|robust|strong)\b", re.IGNORECASE)


def check_margin(explanation: Explanation, facts: dict[str, Any]) -> list[str]:
    signal = Facts.read(facts)
    problems: list[str] = []
    for sentence in sentences_without_dates(explanation, signal):
        # the comma keeps "just" or "well" before it from being read with what follows
        sentence = Sentence(sentence.where, _ABOUT_CASES.sub(_without_cases, sentence.text), sentence.before)
        found = [*_wrong_side(sentence, signal), *_wrong_verdict(sentence, signal),
                 *_wrong_distance(sentence, signal), *_wrong_certainty(sentence, signal)]
        problems += [f"{sentence.where}: {problem}" for problem in dict.fromkeys(found)]
    return problems


def _without_cases(match: re.Match[str]) -> str:
    if match["side"] and re.search(r"threshold$", match.group(), re.IGNORECASE) and _CHANCE_IS.search(match.string[:match.start()]):
        return f"{match['side']} the limit"
    return " THRESHOLD, "


def _wrong_verdict(sentence: Sentence, signal: Facts):
    for match in _VERDICT.finditer(sentence.text):
        if _CONDITION.search(sentence.text[statement_start(sentence.text, match.start()):match.start()]):
            continue
        level = level_at(sentence, match.start(), match.end(), signal)
        if level is None or level.percent is None:
            yield "the chance is compared with the chance needed, but it was not judged."
        elif (bool(match["enough"]) != bool(match["not"])) != (level.percent >= level.needed):
            yield "the chance is put on the wrong side of the chance needed."


def _wrong_certainty(sentence: Sentence, signal: Facts):
    """The result is that of the whole forecast, or of a level in the sentence: one that fits is enough."""
    margins = [level.margin for level in (signal.headline, *(signal.levels.get(w) for w in LEVEL.findall(sentence.text)))
               if level is not None and level.margin is not None]
    if _UNCERTAIN.search(sentence.text) and margins and not any(m.startswith("just") for m in margins):
        yield "the result is called uncertain, but it was clear."
    if _CERTAIN.search(sentence.text) and not any(m.startswith("clearly") for m in margins):
        yield "the result is called certain, against the facts."


def _wrong_side(sentence: Sentence, signal: Facts):
    text = sentence.text
    for match in _SIDE.finditer(text):
        if says_what_the_chance_is_of(text, match):
            continue
        start, end = statement_start(text, match.start()), statement_end(text, match.end())
        before, target = text[start:match.start()], text[match.end():end]
        needed_after, number = _NEEDED.search(target), _PERCENT.search(target)
        compared = needed_after or number or _NEEDED.search(before) or "enough" in match.group().lower()
        condition = _CONDITION.search(re.sub(r"\bfail(?:s|ed)? to\s*$", "", before, flags=re.IGNORECASE))
        if condition or _RULE_AFTER.match(target) or not compared:
            continue
        # "the chance was at least 50%" is a comparison, "at least 50% is needed" a rule
        if match.group().lower() == "at least" and (
                needed_after or _NEEDED.search(before) or not re.search(r"\bchance\s+(?:is|was)\s+$", before, re.IGNORECASE)):
            continue
        level = level_at(sentence, start, end, signal)
        if level is None or level.percent is None:
            yield "the chance is compared with the chance needed, but it was not judged."
            continue
        above, at, below = level.percent > level.needed, level.percent == level.needed, level.percent < level.needed
        # "the 50% needed is below the 53% chance": the comparison the other way round
        beside = number and re.fullmatch(r"\s*(?:(?:the|an?|its)\s+)*", target[:number.start()])
        if beside and not needed_after and float(number[1]) == level.percent and not at:
            above, below = below, above
        if match["at"]:
            exactly = re.match(r"equal|exactly", match.group(), re.IGNORECASE)
            true = at if exactly else above or at
        else:
            true = above if match["above"] else below
        # "not clearly above" may be either side; "not far above" is above
        if re.search(rf"(?:\bnot|n't)\s+{_FAR_WORD}\s+$", before, re.IGNORECASE):
            if not re.search(r"\b(?:far|much|well)\s+$", before, re.IGNORECASE):
                continue
            before = ""
        # "nearly reached the 50% needed": it did not
        if true == bool(NEGATION.search(before[-25:]) or re.search(r"\b(?:nearly|almost)\s+$", before, re.IGNORECASE)):
            yield "the chance is put on the wrong side of the chance needed."


def _wrong_distance(sentence: Sentence, signal: Facts):
    text = sentence.text
    for pattern, close in ((_CLOSE, True), (_FAR, False)):
        for match in pattern.finditer(text):
            start, end = statement_start(text, match.start()), statement_end(text, match.end())
            level = level_at(sentence, start, end, signal)
            if level is None or level.margin is None:
                yield "the text says how close it was, but it was not judged."
                continue
            # "not close", "not far below": the opposite distance
            denied = _NOT_BEFORE.search(text[start:match.start()]) or _NOT_CLOSE.search(match.group())
            if (close != bool(denied)) != level.margin.startswith("just"):
                yield "the text says how close it was in a way that contradicts the facts."
