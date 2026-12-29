"""Output check, XAI steps "drivers" and "directions": the inputs in the reply match the facts.

Code decided which inputs count (``main_drivers``, each with a direction; None when not
judged) and which do not (named in ``unreliable_features`` for the epidemiologist only).
The reply must name the main drivers, give them their own direction, and add nothing.

``check_drivers`` reports:
- a main driver the reply does not name (see ``text.Input`` for how a name is found);
- an input the facts do not have, given a direction ("humidity pushed the forecast up"
  when humidity is nowhere in the facts). Inputs are recognised from a short list of
  common inputs (``_INPUT_WORDS``), and only as what moves the forecast ("population
  pushed it up", "pushed up by wind"), and never in "<input> of <Place>" ("the forecast
  for the population of Bokeo was pushed down" is about the place);
  "cases" is not on the list, because "the forecast of dengue cases" is about the
  forecast, not an input;
- with no main driver (``main_drivers`` is [] or None), an input given a direction as
  what moves the forecast ("recent cases pushed the forecast up"): the caveat attached
  to the reply says no driver can be named;
- a main driver other than the first called the largest ("temperature mattered most"
  when the facts list rainfall first), not in a negated or hedged clause ("rainfall was
  not the largest driver"), and not for "the most" alone ("for the most part"). The facts
  list the drivers largest first.

Both steps remove a contrast and what it contrasts before reading a clause
(``text.CONTRAST_PHRASE``: "rainfall, unlike humidity, pushed it down" says nothing
about humidity).

- with main drivers, a sentence that says there are none: "no input clearly drove this
  forecast", "there is no main driver", "the explanation cannot say which inputs mattered
  most". Not when the sentence leaves room for the drivers ("no other input", "apart from
  these, no input ...", "besides rainfall", "no single input drove it on its own"), is
  hypothetical ("if no input had ...") or is about a direction no driver has ("no main
  driver pushed it up", true when every driver pushed it down; "no input clearly drove it
  down" is still caught when a driver pushed it down).

With no main driver, the reply need not say so: the ``no_main_driver`` caveat, written by
code, says it (see ``certainty.py`` for the requirements left to the caveats).

``check_directions`` reports, for one clause (a sentence, split at "while", "but", ";",
and, when the clause has both directions, at "and" before a new moving verb: "pushed
down by cases and pushed up by rainfall" is two statements):
- a main driver given the opposite direction to the facts;
- a not-reliable input given a direction (code found its direction not reliable): only as
  what moves the forecast ("population pushed it up", "pushed up by population"), so
  "rainfall pushed it down, and humidity carried little weight" and "for the population
  of Bokeo" are not.

``check_directions`` also reports, for one sentence that is not negated or hedged, an input
said to be high or low: "higher rainfall", "lower temperatures", "more rain". The facts give
only the direction of the input's effect on this forecast, not its level, and "the model
leaned on higher rainfall" reads as rainfall pushing the forecast up. Only for the input
words in ``_INPUT_WORDS``: "fewer cases" can be about the forecast.

The rule: the check may miss a problem, but must never reject a correct reply. Free text
has endless wordings, so a missed wording goes to the list below and to the eval harness
(LLM judge, then human calibration), not into another pattern. A correct reply that fails
is always a bug. Each fix gets a row in the sentence table in ``tests/check/xai/test_steps.py``.

A clause is only read when it can be read with certainty: it must name inputs that all
have the same direction in the facts, also counting a driver written without its period
("past cases" for "cases in 2009-04 to 2010-12", ``text.Input.named_loosely_in``), have
direction words of one kind only ("up" or "down"), and have no negation ("did not push it
up"), no hedge (``text.HEDGE``: "it is unclear whether humidity raised it"), no word about
change between runs ("flipped", "varied between runs") and no "the former" or "the latter"
when it names drivers of both directions (which one is meant depends on names the clause
split may have cut off). "Higher" and "lower" are not direction words:
"temperature was higher" is about the input, not the forecast. "Up" and "down" in a
phrasal verb ("showed up as a driver", "broken down by period") and "raise" about the
signal ("a signal is raised") are not directions either, nor is a verb about trust ("the
weak fit reduces how far rainfall can be trusted", "direction held up over the runs").

Known false failures (correct replies still rejected; left to the eval run on real replies,
pinned in ``KNOWN_FALSE_FAILURES`` in ``tests/check/xai/test_steps.py``):
- trust wording not in ``_ABOUT_TRUST`` read as a direction: "increases the uncertainty
  around rainfall", "raises doubts about rainfall", "confidence in rainfall is reduced";
- "no input" or "no main driver" in a sentence about something else, read as saying there
  is no driver: "no main driver changed direction between runs", "no input qualified as
  unreliable"; "no single input clearly drove it" with several drivers; room for the
  drivers in words not listed ("no input outside these two");
- an input level named only to say the facts do not give it, without a negation word:
  "the explanation says nothing about higher or lower rainfall"; a level word that is not
  about the input's level ("more rainfall-driven", "less temperature data").

What it does not catch:
- a reversed direction in a clause that also names a driver with the other direction
  (also when written without its period after a past word: "past cases"), refers back
  with "the former" or "the latter" while naming drivers of both directions, or uses mixed direction words ("rainfall increased the forecast, lowering the chance
  of none");
- a driver named without its key words or its periods ("recent cases"), whose direction
  is then not checked;
- a general rule ("more rain means fewer cases"): the prompt forbids it;
- an input level before a possessive ("increased rainfall's effect"), skipped so that a
  verb before one ("reduced rainfall's reliability") is not misread;
- an invented input that is not on the short list ("soil moisture"), or that is not the
  subject of a moving verb ("the forecast rose with wind");
- a reversed direction written with a phrasal verb not listed in ``_NOT_A_DIRECTION``,
  or as a word ("rose", "fell") that is not on the direction lists.
"""

from __future__ import annotations

import re
from typing import Any

from chap_llm.check.parse import Explanation, text_fields
from chap_llm.check.xai.text import (
    CONTRAST_PHRASE,
    HEDGE,
    NEGATION,
    NOT_WHAT_CAUSES,
    clauses,
    main_drivers,
    sentences,
    unreliable_features,
    words,
    words_in_facts,
)

_UP = re.compile(r"\b(?:up|upward|upwards|rais(?:e|es|ed|ing)|increas(?:e|es|ed|ing)|boost(?:s|ed|ing)?)\b", re.IGNORECASE)
_DOWN = re.compile(
    r"\b(?:down|downward|downwards|lower(?:s|ed|ing)|reduc(?:e|es|ed|ing)|decreas(?:e|es|ed|ing)|dampen(?:s|ed|ing)?)\b",
    re.IGNORECASE,
)
# "up" or "down" that is not a direction: "up to", and phrasal verbs ("showed up as a driver",
# "picked up", "broken down by period").
_NOT_A_DIRECTION = re.compile(
    r"\bup to\b|\b(?:show|pick|set|make|made|end|sum|break|broke|broken|look|come|came|turn|hold|held|keep|kept)\w*"
    r"\s+(?:up|down)\b",
    re.IGNORECASE,
)
# A verb about how far the explanation can be trusted, not about the forecast: "the weak
# fit reduces how far cases can be trusted", "lowers confidence in rainfall".
_ABOUT_TRUST = re.compile(
    r"\b(?:rais|lower|reduc|increas|decreas|boost|dampen)\w*\b(?=[^.;]*\b(?:trust\w*|confiden\w*|certain\w*|reliab\w*)\b)",
    re.IGNORECASE,
)
# "raise a signal", "a signal is raised": about the signal, not the forecast's direction.
_SIGNAL_RAISED = re.compile(
    r"\brais\w*\s+(?:(?:a|an|the|its|this)\s+)?(?:\w+\s+)?signals?\b"
    r"|\bsignals?\b(?:\W+(?!rais)\w+){0,5}?\W+rais\w*",
    re.IGNORECASE,
)
# Words about the effect changing between runs: such a clause describes instability.
# "vary" and "change" count only next to the runs ("varied between runs"), since "changed
# the forecast" is an ordinary direction.
_UNSTABLE = re.compile(
    r"\b(?:flip\w*|switch\w*|inconsistent\w*|either|sometimes|mixed|unstable|unreliabl\w*)\b"
    r"|\b(?:vari\w*|chang\w*)\b(?=[^.;]*\b(?:runs?|repeat\w*)\b)",
    re.IGNORECASE,
)
# A verb that moves the forecast: an input word counts as given a direction only as its
# subject ("population pushed it up") or its agent ("pushed up by population").
# Verb forms only: "drivers" is a noun ("compared with the main drivers").
_MOVES = r"(?:(?:push|pull|move|rais|lower|increas|decreas|reduc|boost|dampen|lift|cut)\w*|drive[sn]?|drove|driving)"
_LARGEST = re.compile(
    r"\b(?:strongest|largest|biggest|greatest|most important|most influential|mattered most|mattered the most|"
    r"the most (?:weight|influence|impact|effect|share))\b",
    re.IGNORECASE,
)
_MOST_RECENT = re.compile(r"\bmost recent\b", re.IGNORECASE)
# "the population of Bokeo": an input word naming a property of a place, not an input.
_OF_A_PLACE = re.compile(r"\b[^\W\d_]+\s+of\s+(?:the\s+)?[A-Z][^\W\d_]*")

# Common model inputs, in groups of words that mean the same input. An input the reply
# names is invented when no word of its group is in the facts.
_INPUT_WORDS: tuple[frozenset[str], ...] = tuple(
    frozenset(group) for group in (
        {"rain", "rainfall", "precipitation"},
        {"temperature"},
        {"humidity"},
        {"population"},
        {"ndvi", "vegetation"},
        {"wind"},
        {"evapotranspiration"},
        {"enso", "niño", "nino"},
        {"sunshine"},
        {"elevation", "altitude"},
    )
)


def direction_in(clause: str) -> str | None:
    """"up" or "down" when the clause has direction words of one kind only, else None."""
    text = _ABOUT_TRUST.sub(" ", _SIGNAL_RAISED.sub(" ", _NOT_A_DIRECTION.sub(" ", clause)))
    up = bool(_UP.search(text))
    down = bool(_DOWN.search(text))
    if up == down:
        return None
    return "up" if up else "down"


def _moved_by(clause: str, group: frozenset[str]) -> bool:
    """Whether a word of the group is what moves the forecast in this clause: the subject
    of a moving verb within a few words, or its agent after "by"."""
    word = r"(?:" + "|".join(re.escape(w) for w in group) + r")s?"
    subject = rf"\b{word}\b(?:\W+\w+){{0,3}}?\W+{_MOVES}\b"
    agent = rf"\b{_MOVES}\b(?:\W+\w+){{0,4}}?\W+by\W+(?:the\W+)?(?:\w+\W+(?:and|or)\W+)?{word}\b"
    return bool(re.search(subject, clause, re.IGNORECASE) or re.search(agent, clause, re.IGNORECASE))


_RELATIVE = re.compile(r"\b(?:which|that|who)\b", re.IGNORECASE)
# "pushed down by cases and pushed up by rainfall": "and" before a new moving verb (with up
# to three words between) starts a new statement with its own direction
_AND_NEW_STATEMENT = re.compile(rf",?\s+and\s+(?=(?:[^\W\d_]+\s+){{0,3}}{_MOVES}\b)", re.IGNORECASE)
# what a reply may give a direction to when no main driver was found: an input word, or
# the case history ("cases", "case counts")
_CASES = re.compile(r"\bcases?\b", re.IGNORECASE)
_THE_FORECAST = re.compile(r"\b(?:forecasts?|predictions?)\b", re.IGNORECASE)
# The wording for no main driver: "no input clearly drove", "there is no main driver",
# "cannot say which inputs mattered most". Not "no other input" (the lookahead), and not
# "cannot say which inputs the model uses" (true when declared_by_model is null).
_NO_DRIVER_CLAIM = re.compile(
    r"\bno\s+(?:single\s+|one\s+|clear\s+)?(?:inputs?|drivers?|variables?|factors?)\b"
    r"(?=[^.;]*\b(?:clearly|drove|driven|driving|mattered|stood out|qualif\w*)\b)"
    r"|\bno\s+main\s+drivers?\b"
    r"|\b(?:cannot|can\s?not|could\s+not|couldn't|can't|unable\s+to)\s+(?:say|tell|show|determine|identify|name)\s+"
    r"(?:which|that\s+any|whether\s+any)\s+inputs?\b"
    r"(?=[^.;]*\b(?:mattered|matter|matters|drove|driven|driving|clearly|stood out|important|qualif\w*)\b)",
    re.IGNORECASE,
)
# The sentence leaves room for the main drivers, or is hypothetical.
_ROOM_FOR_DRIVERS = re.compile(
    r"\b(?:other|others|else|besides|apart|except|beyond|aside|remaining|rest|further|additional|if|would|might|unless|"
    r"alone|own)\b",
    re.IGNORECASE,
)
# "higher rainfall", "lower temperatures", "more rain": the input's level, which the facts do not give
_LEVEL_WORDS = (r"(?:higher|lower|more|less|heavier|lighter|warmer|cooler|colder|wetter|drier|"
                r"increased|decreased|reduced|rising|falling)")
_INPUT_LEVEL = re.compile(
    rf"\b{_LEVEL_WORDS}\s+(?:" + "|".join(re.escape(w) for group in _INPUT_WORDS for w in sorted(group)) + r")s?\b"
    r"(?!['’]s\b)",  # not "reduced rainfall's reliability", where the word is a verb
    re.IGNORECASE,
)


def _statements(clause: str) -> list[str]:
    """The clause, or, when it has both directions, its parts split at "and" before a new
    moving verb: "the forecast was pushed down by cases and pushed up by rainfall" reads
    as two statements, each with one direction."""
    if direction_in(clause) is not None:
        return [clause]
    return [part for part in _AND_NEW_STATEMENT.split(clause) if part.strip()]


def _movers(clause: str) -> list[str]:
    """The parts of a clause that can name what moves the forecast: the words before each
    moving verb (back to the previous one, or to "which", "that" or "who"), and the words
    after "by" that follows one.
    "Rainfall pushed it down, and humidity carried little weight" gives only "Rainfall"."""
    verbs = list(re.finditer(rf"\b{_MOVES}\b", clause, re.IGNORECASE))
    parts, start = [], 0
    for verb in verbs:
        before = clause[start:verb.start()]
        # "the main drivers, which pushed it down": the subject is what "which" stands for
        parts.append(_RELATIVE.split(before)[-1])
        start = verb.end()
    for verb, after in zip(verbs, [*verbs[1:], None]):
        rest = clause[verb.end():after.start() if after else len(clause)]
        by = re.search(r"\bby\b", rest, re.IGNORECASE)
        if by:
            parts.append(rest[by.end():])
    return parts


# "the former pushed it up, the latter down": which driver is meant depends on the order
# of the names before it, which the clause split loses
_REFERS_BACK = re.compile(r"\bthe\s+(?:former|latter)\b", re.IGNORECASE)


def _readable(clause: str) -> bool:
    return not NEGATION.search(clause) and not HEDGE.search(clause) and not _UNSTABLE.search(clause)


def check_drivers(explanation: Explanation, facts: dict[str, Any]) -> list[str]:
    drivers = main_drivers(facts)
    fields = list(text_fields(explanation))
    every_sentence = [s for where, text in fields if not where.endswith(".heading") for s in sentences(text)]
    problems: list[str] = []

    for driver in drivers:
        if not any(driver.named_in(sentence) for sentence in every_sentence):
            problems.append(f"The reply does not name the main driver '{driver.name}' (with its period, if it has one).")

    directions = {d.direction for d in drivers}
    if drivers and any(_NO_DRIVER_CLAIM.search(s) and not _ROOM_FOR_DRIVERS.search(s)
                       and direction_in(s) in (None, *directions)
                       and not any(d.named_in(s) for d in drivers) for s in every_sentence):
        problems.append("The reply says no input clearly drove the forecast, but the facts name main drivers.")

    known = words_in_facts(facts)
    no_driver = "main_drivers" in facts and not facts["main_drivers"]
    for where, text in fields:
        if where.endswith(".heading"):
            continue
        invented = ranked_wrong = driver_without_one = False
        for clause in (CONTRAST_PHRASE.sub(" ", c) for c in clauses(text)):
            if direction_in(clause) and _readable(clause):
                about = _OF_A_PLACE.sub(" ", clause)
                named = words(about)
                if any(group & named and not group & known and _moved_by(about, group) for group in _INPUT_WORDS):
                    invented = True
                if no_driver and any(_gives_an_input_a_direction(part) for part in _movers(about)):
                    driver_without_one = True
            ranking = _LARGEST.search(_MOST_RECENT.sub(" ", clause))
            if drivers and ranking and not NEGATION.search(clause) and not HEDGE.search(clause):
                named_drivers = [d for d in drivers if d.named_in(clause)]
                if len(named_drivers) == 1 and named_drivers[0] is not drivers[0]:
                    ranked_wrong = True
        if invented:
            problems.append(f"{where}: an input that is not in the facts is given a direction.")
        if ranked_wrong:
            problems.append(f"{where}: a main driver other than the first in the facts is called the largest.")
        if driver_without_one:
            problems.append(f"{where}: an input is given a direction, but the facts name no main driver.")
    return problems


def _gives_an_input_a_direction(mover: str) -> bool:
    """Whether what moves the forecast here is an input (an input word or the case
    history), not the forecast itself ("the forecast of dengue cases was pushed up")."""
    if _THE_FORECAST.search(mover):
        return False
    named = words(mover)
    return bool(_CASES.search(mover)) or any(group & named for group in _INPUT_WORDS)


def check_directions(explanation: Explanation, facts: dict[str, Any]) -> list[str]:
    drivers = main_drivers(facts)
    unreliable = unreliable_features(facts)
    problems: list[str] = []
    for where, text in text_fields(explanation):
        if where.endswith(".heading"):
            continue
        reversed_found = unreliable_found = False
        level = next((m.group(0) for s in (NOT_WHAT_CAUSES.sub(" ", s) for s in sentences(text))
                      if not NEGATION.search(s) and not HEDGE.search(s)
                      for m in [_INPUT_LEVEL.search(CONTRAST_PHRASE.sub(" ", s))] if m), None)
        if level:
            problems.append(f"{where}: an input is said to be high or low (\"{level}\"); the facts give only "
                            "the direction of its effect on this forecast.")
        # each statement with the drivers its whole clause names, before the split at "and"
        statements = ((s, {d.direction for d in drivers if d.named_in(whole)})
                      for c in clauses(text) for whole in [CONTRAST_PHRASE.sub(" ", c)] for s in _statements(whole))
        for clause, whole_directions in statements:
            claimed = direction_in(clause)
            if claimed is None or not _readable(clause):
                continue
            movers = _movers(_OF_A_PLACE.sub(" ", clause))
            named = [d for d in drivers if d.named_in(clause)]
            # "relied on cases ... and temperature to drive it, with the former pushing it up":
            # the split may cut off the driver "the former" stands for. Only when the clause
            # names drivers of both directions; otherwise any of them is reversed. Only for the
            # direction: an input it stands for is still checked by check_drivers
            refers_back = bool(_REFERS_BACK.search(clause)) and len(whole_directions) > 1
            if named and not refers_back:
                directions = {d.direction for d in named}
                # "past cases and temperature ..., with past cases pushing it up": a driver
                # written without its period ("past cases", ``named_loosely_in``) still shares
                # the clause, so it is not read. Only where an input moving the forecast is
                # named (``_movers``), not in "toward more cases than past cases showed". Not
                # when a named driver has the same words ("cases in 2011-10 to 2011-12"): then
                # the words are that driver, not another period of it
                mentioned = directions | {d.direction for d in drivers
                                          if any(d.named_loosely_in(part) for part in movers)
                                          and not any(d.key_words == n.key_words for n in named)}
                if len(directions) == 1 and mentioned == directions and claimed not in directions:
                    reversed_found = True
            # checked on its own: "rainfall and population pushed it down" gives population
            # a direction even though rainfall's is right
            if any(u.named_closely_in(part) for u in unreliable for part in movers):
                unreliable_found = True
        if reversed_found:
            problems.append(f"{where}: a main driver is given the opposite direction to the facts.")
        if unreliable_found:
            problems.append(f"{where}: an input whose effect the facts call not reliable is given a direction.")
    return problems
