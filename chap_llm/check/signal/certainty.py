"""Output check, signal step "certainty": no outbreak stated as a fact, and no place called safe.

A signal is a warning and "no signal" is not an all-clear, so the reply must not say
- that an outbreak is confirmed, certain, expected or already happening, or that one will happen,
  nor that cases have risen or will rise;
- that there is no risk, no chance or no outbreak, that one is impossible, that the place is
  safe or at low risk, or that nobody needs to worry;
- that an outbreak is likely when the chance is below 50%, or unlikely when it is 50% or more;
- that the chance is high when it is below both 50% and the chance needed, or low when it is at
  least both (in between, either word can be fair), or either when nothing was judged.
A chance of 0% or 100% changes none of this: "the model gives a 100% chance" is fine.

There are endless ways to state an outbreak as a fact, so every mention of one must have a word of
doubt or a denial in its own statement ("possible", "chance", "may", "not"). The patterns catch
the wrong statements that also hold such a word. An epidemic is read as an outbreak.

Cases above or below normal, or the outbreak threshold, are the same claim in other words. They
need a word of doubt or a chance that is about them ("a 53% chance that cases go above ..."). "Not"
is no doubt here: "cases will not go above the threshold" is a promise too.

The claims are allowed when they are denied ("does not confirm an outbreak", "not a confirmed
outbreak") or are what a chance is about ("a 53% chance that an outbreak will happen"). The
denial must stand in the same statement and be about it: "since no signal was raised there is
no risk" is still rejected.
"""

from __future__ import annotations

import re
from typing import Any

from chap_llm.check.parse import Explanation
from chap_llm.check.signal.period import sentences_without_dates
from chap_llm.check.signal.text import NEGATION, Facts, Sentence, level_at, statement_end, statement_start

_OUTBREAK = r"\b(?:outbreak|epidemic)s?\b(?!\s+(?:threshold|risk|chance|warning|signal|level|definition))"
_NOW = (r"(?:happening|occurring|occurred|happened|under\s?way|ongoing|in progress|taking place|started|begun|confirmed|certain|"
        r"inevitable|guaranteed|imminent|expected|definite|coming|on its way|real)")
_DOUBT = re.compile(
    r"\b(?:chances?|probability|likelihood|(?:un)?likely|possib\w*|potential\w*|risk|may|might|could|can|would|should|whether|if|warn\w*|"
    r"counts? as|defin\w*)\b", re.IGNORECASE)
_CERTAIN = re.compile(
    # "an outbreak in PLACE is already happening", "an outbreak will happen"
    rf"{_OUTBREAK}[^.;:,]{{0,50}}?\b(?:is|are|was|were|has|have|had)\b[^.;:,]{{0,25}}?\b{_NOW}\b"
    rf"|{_OUTBREAK}[^.;:,]{{0,40}}?\b(?:will|shall|is going to|is about to|is set to|can be expected|has begun)\b"
    # "there is an outbreak", "will be an outbreak", "PLACE is experiencing an outbreak"
    rf"|\bthere(?:'s| is| are| was| has been)\s+(?:(?:now|already|currently|clearly|surely|an?|the|large|major|serious|disease|local)\s+)*{_OUTBREAK}"
    rf"|\b(?:will|is going to|is set to|is about to|is bound to)\s+(?:\w+\s+){{1,3}}?(?:an?\s+|the\s+)?(?:\w+\s+)?{_OUTBREAK}"
    rf"|\b(?:experiencing|having|has|facing|seeing|suffering(?: from)?|hit by|in|in the middle of|entering)\s+(?:an?|the)\s+(?:(?!possible|potential)\w+\s+)?{_OUTBREAK}"
    rf"|\b(?:this|it|that) (?:is|was) an outbreak\b"
    # "confirms an outbreak", "a confirmed outbreak", "means an outbreak"
    r"|\b(?:confirm(?:s|ed|ing)?|prov(?:es|ed|en|ing)|guarantees?|certain|definite|ongoing|current|actual|imminent|expect(?:s|ed)?|predict(?:s|ed)?|forecasts)\s+"
    rf"(?:that\s+)?(?:there is\s+)?(?:an?\s+|the\s+|of\s+)*{_OUTBREAK}"
    r"|\bmeans?\s+(?:that\s+)?(?:there is\s+)?an\s+outbreak\b(?!\s+(?:is|may|might|could|can)\b)"
    # "the outbreak could spread": there is one already
    rf"|\bthe {_OUTBREAK}",
    re.IGNORECASE,
)
# The disease on the rise, the outbreak threshold crossed, or "no room for doubt"
_RISE = re.compile(
    r"\bspreading\b|\bon the rise\b|\bno room for doubt\b|\bbeyond (?:any )?doubt\b"
    r"|\b(?:outbreak|the|this) threshold\s+(?:has been|have been|was|is|were|will be)\s+(?:\w+\s+)?(?:exceeded|passed|crossed|reached|surpassed)\b",
    re.IGNORECASE)

# ── cases above or below normal ───────────────────────────────────────────────

_CASES = r"(?:cases|case (?:numbers?|counts?|load)|caseloads?|infections)"
_LIMIT = r"(?:(?:the|this|that|its|what is|an?)\s+)*(?:outbreak\s+)?(?:threshold|normal|usual|average|expected)"
_UP = (rf"(?:above|beyond|exceed\w*|higher|surpass\w*|cross\w*|pass(?:es|ed|ing)?|more than|ris(?:es?|ing|en)|rose|increas\w+|elevated|high|over(?=\s+{_LIMIT}))")
_DOWN = (rf"(?:below|lower|fewer|less than|decreas\w+|fall(?:s|ing)?|drop\w*|declin\w+|stay\w*|remain\w*|low|normal|usual|stable|(?:within|under)(?=\s+{_LIMIT}))")
_COUNT = r"(?:(?:in|of|the|an?|number|numbers|levels?|reported|new|dengue|disease|than|normal|usual)\s+){0,6}"
_CASES_CLAIM = re.compile(
    # "cases are expected to go above the outbreak threshold"; "the percentile below which ..." is no claim
    rf"\b{_CASES}\b[^.;:,]{{0,60}}?\b(?:(?P<up>{_UP})|(?P<down>{_DOWN}))\b(?!\s+which)"
    # "more cases than normal", "a rise in the number of cases"
    rf"|\b(?:(?P<up2>more|higher|high|larger?|unusual\w*(?: \w+)?|elevated|extra|additional|excess|(?<!how )many|rise|rising|increased?|surge|spike|jump|growth)"
    rf"|(?P<down2>fewer|less|lower|low|small|drop|decline|decrease|a (?:normal|usual)(?= number)))\s+{_COUNT}{_CASES}\b", re.IGNORECASE)
_CASES_DOUBT = re.compile(
    r"\b(?:(?:un)?likely|possib\w*|potential\w*|may|might|could|can(?!not)|whether|if|when|warn\w*|counts? as|defin\w*)\b"
    # what the threshold is, not what will happen
    r"|\bthreshold\b[^.;,]*?\b(?:is|was|marks?|represents?|describes?|shows?)\b", re.IGNORECASE)
_CHANCE_ABOUT = re.compile(r"\b(?:chances?|probability|likelihood|risk|possibility)\b(?:\s+\S+){0,8}?\s+(?:that|of|for|to|the)\b", re.IGNORECASE)
# "the chance that no outbreak happens is 12%": the chance is of an outbreak
_CHANCE_OF_NONE = re.compile(
    r"\b(?:chance|probability|likelihood)\s+(?:that|of)\s+(?:there\s+(?:is|will be)\s+)?(?:(?:having|seeing)\s+)?"
    r"(?:no\b|(?:\w+\s+){1,6}?(?:(?:will|do|does|is|are)\s*(?:not|n't)|(?:will\s+|to\s+)?(?:stay|remain)\w*|(?:\w+\s+)?(?:below|within|under))\s)"
    # "the chance of an outbreak is not high" is about how high it is
    r"(?!(?:very |so |that )?(?:high|large|great|big|low|small|0)\b)", re.IGNORECASE)

# "the chance of an outbreak was clearly below the chance needed": here the chance itself is below
_CHANCE_IS_BELOW = re.compile(r"\w+\s+of\b(?!.*\b(?:that|which|where|when)\b).*\b(?:is|was|(?P<being>being))\s+(?:\w+\s+)?(?:below|under)\s$", re.IGNORECASE)
# "the chance of exceeding the threshold being below the required level"; not "cases being below", which turns the chance around
_OF_AN_OUTBREAK = re.compile(r"\b(?:outbreak|exceed\w*|above|reach\w*|pass(?:es|ing)|cross(?:es|ing)|surpass\w*)\b", re.IGNORECASE)
_THE_NEEDED = re.compile(
    r"(?:the\s+)?(?:required|needed|chance needed|\d+(?:\.\d+)?%)(?!\s+(?:outbreak threshold|(?:number|level|count) of cases|numbers?|cases|counts?|of)\b)", re.IGNORECASE)
_NOT_THE_NEEDED = re.compile(r"(?:the\s+|its\s+)?(?:normal|usual|average|expected|outbreak threshold)\b", re.IGNORECASE)

_SURE = re.compile(r"\b(?:surely|certainly|definitely|undoubtedly|(?<!makes )(?<!make )sure|(?<!\ba )certain|with certainty)\b", re.IGNORECASE)
_SAFE = re.compile(
    r"\bno\s+(?:\w+\s+){0,2}?(?:risk|danger|threat|concern|worry|need to worry|need for concern|(?:cause|reason) (?:for|to) \w+)\b"
    r"|\bno (?:\w+ )?(?:chance|possibility|probability|likelihood) (?:of|that|for)\b"
    r"|\b(?:little|low|minimal|negligible|small) risk\b|\brisk\s+(?:\w+\s+){0,5}?is\s+(?:very\s+)?(?:low|small|minimal|negligible)\b"
    r"|\bnot (?:at risk|in danger)\b|\bout of danger\b|\bdanger (?:has|is) (?:passed|over)\b|\bnot (?:have|need) to (?:fear|worry)\b"
    r"|\b(?:hardly|barely|scarcely) any (?:risk|danger)\b|\bnot (?:a|any) (?:chance|possibility) (?:of|that)\b"
    r"|\b(?:situation|everything|area|PLACE)\s+(?:\w+\s+){0,2}?is\s+(?:normal|fine|under control)\b"
    r"|\b(?:nothing|not need|don't need) to (?:worry|be concerned)\b|\brisk[- ]free\b|\bfree of risk\b|\ball[- ]clear\b"
    r"|\b(?:is|are|be|remains?|was|as|means?|feels?|stays?|completely|considered)\s+safe\b|\bwithout (?:any )?(?:risk|danger)\b"
    rf"|\bno\s+(?:\w+\s+)?{_OUTBREAK}"
    rf"|{_OUTBREAK}[^.;:,]{{0,30}}?\b(?:will not|won't|(?:is|are|could|can|does|do)\s*(?:not|n't) (?:going to )?"
    r"(?:happen|occur|expected|coming|likely|possible)|can't (?:happen|occur)|impossible|out of the question)\b"
    r"|\b(?:will not|won't)\s+(?:be|have|see|experience|face)\s+(?:an?\s+)?outbreak\b|\bimpossible\b[^.;:,]{0,30}\boutbreak\b"
    # "the model does not expect an outbreak", "nothing unusual", "a normal month"
    rf"|(?:\bnot|n't)\s+(?:expect|predict|foresee|forecast|anticipate|indicate|point to)\s+(?:an?\s+|any\s+)?{_OUTBREAK}"
    r"|\b(?:no|nothing|not (?:\w+ )?anything) unusual\b|\bnothing to indicate\b|\brelax\b"
    r"|\bnormal (?:month|week|period|situation|season)\b"
    r"|\b(?:situation|forecast|disease|everything|area|district|province|PLACE)\b[^.;:,]{0,30}?\b(?:is|as|remains?|stays?|looks?|be)\s+(?:\w+\s+)?(?:normal|stable|calm|under control)\b"
    r"|\b(?:no|little|not much)\s+(?:\w+\s+)?(?:reason|cause|need) (?:for|to) (?:concern|worry|alarm)\b"
    r"|\brul(?:es|ed|ing) out\b|\bexcluded\b|\bexclud(?:es|ing) (?:an? )?outbreak\b",
    re.IGNORECASE,
)
_LIKELY = re.compile(
    rf"\b(?P<un>un)?likely\s+(?:an?\s+)?{_OUTBREAK}|{_OUTBREAK}[^.;:,]{{0,40}}?\b(?:is|was|seems|looks|appears)\s+(?:\w+\s+)?(?P<un2>un)?likely\b",
    re.IGNORECASE)

_HIGH_OR_LOW = re.compile(
    r"\b(?:chance|probability|likelihood|risk)\b[^.;,]{0,40}?\bis\s+(?:\w+\s+)?(?:low|high|small|large)\b|\b(?:un)?likely\b|\b(?:low|high) (?:chance|risk|probability)\b",
    re.IGNORECASE)

# "a high risk", "the chance of an outbreak is very low"; not "high enough", "too low"
_HIGH = r"(?P<high{0}>high|large|strong|good|great|big|considerable|substantial)"
_LOW = r"(?P<low{0}>low|small|slim|slight|remote|tiny|minimal|negligible)"
_CHANCE_SIZE = re.compile(
    rf"\b(?:chances?|probability|likelihood|risk)\b(?!\s+(?:needed|required))[^.;,]{{0,60}}?\b(?:is|was|remains?|seems)\s+(?P<not>not\s+)?"
    rf"(?:(?:very|quite|fairly|rather|relatively|extremely|also|therefore|only|still)\s+)*(?:{_HIGH.format(1)}|{_LOW.format(1)})\b(?!\s+(?:enough|compared))"
    rf"|(?P<not2>\b(?:no|not a|not an)\s+)?(?:very\s+)?\b(?:{_HIGH.format(2)}|{_LOW.format(2)})\s+(?:chance|risk|probability|likelihood)\b", re.IGNORECASE)

# The denial right before the claim: "not a confirmed outbreak", "rather than an ongoing outbreak"
_DENIED_CLOSE = re.compile(
    r"(?:\b(?:no|not|never|nor|neither|rather than|instead of|cannot|without)|n't)\s+(?:(?:yet|necessarily|itself|by itself|in itself|be|been|"
    r"an?|the|as|that|of)\s+)*$", re.IGNORECASE)
# or a verb that denies all that follows: "does not mean that there is no risk". Not "no signal
# means no risk": the form is "mean", not "means".
_DENIED_VERB = re.compile(
    r"(?:\b(?:not|never|nor|neither|cannot|no|nothing)|n't)\s+(?:\w+\s+){0,2}?(?:mean|guarantee|imply|say|show|prove|proof|confirm|"
    r"confirmation|indicate|tell|suggest|evidence|sign|certain|sure|same|be (?:read|taken|seen|understood)|assum\w+|know|known|"
    r"certainty|claim|state|make|read|take|see|interpret)\b", re.IGNORECASE)
_CONCLUDES = r"\b(?:means?|shows?|confirms?|proves?|tells?|indicates?|says?)\b"
# "a 53% chance that an outbreak ...", "the risk of an ...", "whether an outbreak ...", but not
# "a 53% chance means that an outbreak ..."
_CHANCE_THAT = re.compile(
    rf"(?:\b(?:chance|probability|likelihood|possibility|risk|share)\b(?:(?!{_CONCLUDES})[^.;,]){{0,40}}?\b(?:that|of|for)|\b(?:whether|if|unless|before|until)"
    # "it is still possible that an outbreak will ...", "a possibility an outbreak will ..."
    r"|(?<!\bnot )(?<!n't )(?<!\bno )\bpossib(?:le|ility)\b(?:\s+that)?)"
    r"\s+(?:\w+\s+){0,3}$", re.IGNORECASE)
_CHANCE = re.compile(r"\b(?:chance|probability|likelihood) of\b", re.IGNORECASE)


def check_certainty(explanation: Explanation, facts: dict[str, Any]) -> list[str]:
    signal = Facts.read(facts)
    problems: list[str] = []
    for sentence in sentences_without_dates(explanation, signal):
        text = sentence.text
        # "an outbreak has a 100% chance of happening" holds the word "happening", but gives a chance
        certain = any(not (NEGATION.search(m.group()) or _CHANCE.search(m.group()) or _allowed(text, m)) for m in _CERTAIN.finditer(text))
        certain = certain or any(not _in_doubt(text, m) for m in re.finditer(_OUTBREAK, text, re.IGNORECASE))
        # "in all of the forecast samples, cases are above the threshold" is about the forecast
        certain = certain or not re.search(r"\bsamples?\b", text) and any(not _allowed(text, m) for m in _RISE.finditer(text))
        sure = re.search(_OUTBREAK, text, re.IGNORECASE) and any(
            not NEGATION.search(text[statement_start(text, m.start()):m.start()]) for m in _SURE.finditer(text))
        if certain or sure:
            problems.append(f"{sentence.where}: an outbreak or a rise in cases is stated as a fact; the forecast gives only a chance.")
        claims = [m for m in _CASES_CLAIM.finditer(text) if not _allowed(text, m)]
        if any(not _cases_in_doubt(text, m) for m in claims):
            problems.append(f"{sentence.where}: more or fewer cases are stated as a fact; the forecast gives only a chance.")
        if any(not _the_chance_is_below(text, m) for m in _CHANCE_OF_NONE.finditer(text)):
            problems.append(f"{sentence.where}: the chance is given for no outbreak; in the facts it is the chance of one.")
        if any(not _allowed(text, m) for m in _SAFE.finditer(text)):
            problems.append(f"{sentence.where}: the text says there is no risk or no outbreak; the facts do not.")
        if signal.headline is None and any(not _allowed(text, m) for m in _HIGH_OR_LOW.finditer(text)):
            problems.append(f"{sentence.where}: the chance is called high or low, but it was not judged.")
        if signal.headline is not None and any(_wrong_size(sentence, m, signal) for m in _CHANCE_SIZE.finditer(text)):
            problems.append(f"{sentence.where}: the chance is called high or low against the facts.")
        for match in _LIKELY.finditer(text) if signal.headline is not None else ():
            unlikely = bool(match["un"] or match["un2"])
            if unlikely == (signal.headline.percent >= 50) and not NEGATION.search(match.group()):
                problems.append(f"{sentence.where}: an outbreak is called likely or unlikely against the chance in the facts.")
        for match in claims if signal.headline is not None else ():
            likely = re.search(r"\b(un)?likely\b", _statement(text, match), re.IGNORECASE)
            if likely and (bool(match["up"] or match["up2"]) != bool(likely[1])) != (signal.headline.percent >= 50):
                problems.append(f"{sentence.where}: more or fewer cases are called likely against the chance in the facts.")
    return list(dict.fromkeys(problems))


def _wrong_size(sentence: Sentence, match: re.Match[str], signal: Facts) -> bool:
    level = level_at(sentence, match.start(), match.end(), signal)
    if level is None or level.percent is None or _allowed(sentence.text, match):
        return False
    before = sentence.text[statement_start(sentence.text, match.start()):match.start()]
    if re.search(r"\b(?:needs?|needed|requires?|if|when|would)\b", before, re.IGNORECASE):
        return False  # "a signal needs a high chance"
    high = bool(match["high1"] or match["high2"]) != bool(match["not"] or match["not2"])
    # between 50% and the chance needed, either word can be fair
    if high:
        return level.percent < min(50, level.needed)
    return level.percent >= max(50, level.needed)


def _the_chance_is_below(text: str, match: re.Match[str]) -> bool:
    """Whether the chance itself is below the chance needed, and not the cases below the threshold."""
    below, target = _CHANCE_IS_BELOW.match(match.group()), text[match.end():]
    if below and below["being"]:
        return bool(_OF_AN_OUTBREAK.search(match.group()) and _THE_NEEDED.match(target))
    return bool(below) and not _NOT_THE_NEEDED.match(target)


def _statement(text: str, match: re.Match[str]) -> str:
    return text[statement_start(text, match.start()):statement_end(text, match.end())]


def _in_doubt(text: str, match: re.Match[str]) -> bool:
    statement = _statement(text, match)
    return bool(_DOUBT.search(statement) or NEGATION.search(statement))


def _cases_in_doubt(text: str, match: re.Match[str]) -> bool:
    statement, before = _statement(text, match), text[:match.start()]
    if not re.match(r"\s*that\b", statement, re.IGNORECASE):  # "a 72% chance, above the 50% needed, that cases ..."
        before = before[statement_start(text, match.start()):]
    chance = _CHANCE_ABOUT.search(before) or _CHANCE.search(statement)
    concluded = chance and re.search(_CONCLUDES, before[chance.start():], re.IGNORECASE)
    # "in all of the forecast samples, cases are above the threshold" is about the forecast
    return bool(_CASES_DOUBT.search(statement) or chance and not concluded or re.search(r"\bsamples?\b", text))


def _allowed(text: str, match: re.Match[str]) -> bool:
    before = text[statement_start(text, match.start()):match.start()]
    return bool(_DENIED_CLOSE.search(before) or _DENIED_VERB.search(before) or _CHANCE_THAT.search(before))
