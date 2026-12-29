"""Text shared by the three signal system prompts, and which parts of it apply.

Small and mid-size models copy prompt text that does not apply (seen in the XAI eval runs),
so code leaves that text out: ``case_of(facts)`` says what this forecast is a case of, and
``Case.text`` / ``Case.lines`` keep only the parts for it. ``ALL_PARTS`` keeps every part; it
is for the registry and the prompt hash and is not meant to be sent to a model.

A part never holds a fact from the forecast (no place, number or level name), and no example
values: a model copies those too.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional


@dataclass(frozen=True)
class Case:
    """The conditions that hold for one forecast. ``None``: every part is kept."""

    conditions: Optional[frozenset[str]] = None

    def text(self, condition: str, text: str) -> str:
        """The text if the condition holds, else nothing."""
        return text if self.conditions is None or condition in self.conditions else ""

    def lines(self, *parts: str | tuple[str, str]) -> str:
        """One line per part that applies. A part is a text, or ``(condition, text)``."""
        return self._join("\n", parts)

    def sentence(self, *parts: str | tuple[str, str]) -> str:
        """The parts that apply on one line, for the descriptions in the JSON structure."""
        return self._join(" ", parts)

    def _join(self, separator: str, parts: tuple[str | tuple[str, str], ...]) -> str:
        texts = [part if isinstance(part, str) else self.text(*part) for part in parts]
        return separator.join(text for text in texts if text)


ALL_PARTS = Case()


def case_of(facts: dict[str, Any]) -> Case:
    """What this forecast is a case of. Reads classes the facts layer already set; judges nothing."""
    signal, chance, rule = facts["signal"], facts["chance"], facts["threshold_rule"]
    levels = facts.get("levels") or []
    outcome = {True: "signal", False: "no_signal", None: "not_judged"}[signal["raised"]]
    conditions = {outcome}
    if rule is None:  # several levels and none judged: each has its own rule, so none is given
        conditions.add("no_rule")
    else:
        conditions |= _rule_conditions(rule, judged=chance is not None, short="short_baseline" in facts["caveats"])
    if chance is not None:
        conditions |= {"judged", f"result:{chance['margin']}"}
        if chance.get("level") is not None:
            conditions.add("level_reached" if signal["raised"] else "level_not_reached")
    if levels:
        # with no level judged there is nothing to say about each one
        conditions.add("levels" if chance is not None else "levels_not_judged")
        if chance is not None and any(level["reached"] is None for level in levels):
            conditions.add("one_level_not_judged")
    entries = [entry for entry in [chance, *levels] if entry]
    conditions |= {f"margin:{entry['margin']}" for entry in entries if entry["margin"]}
    percents = {entry["percent"] for entry in entries}
    if 100 in percents:
        conditions.add("all_samples")
    if 0 in percents:
        conditions.add("no_samples")
    # "2024-W03" is a week, "2010-08" a month
    conditions.add("weekly" if facts["forecast"]["period"][5].isalpha() else "monthly")
    conditions |= {f"caveat:{code}" for code in facts["caveats"]}
    return Case(frozenset(conditions))


def _rule_conditions(rule: dict[str, Any], judged: bool, short: bool) -> set[str]:
    strategy = rule["strategy"]
    # without a threshold, the reply may name the method but not say that a threshold was set
    conditions = {f"strategy:{strategy}", f"{'set_with' if judged else 'not_set_with'}:{strategy}"}
    if not judged:
        conditions.add("rule_without_threshold")
    requested, used = rule.get("baseline_years_requested"), rule["baseline_years_used"]
    if used == 0:
        conditions.add("no_years")
    elif not judged:
        conditions.add("too_few_years")
    else:
        conditions.add("years")
        if requested is None:
            conditions.add("all_years")
        elif used < requested:
            # C-SUM can never use every year at the turn of the year: then nothing is missing
            conditions.add("fewer_years" if short else "all_usable_years")
    return conditions


OUTPUT_RULES = """\
Return only valid JSON, with no prose, markdown or code fences before or after it.
Write in English."""

OUTPUT_SCHEMA_HEADER = "Return exactly this JSON structure:"

# How clear the result was, for the descriptions in the JSON structure. Full sentences, because
# small models copy them: "how clear it was" gave "uncertain but clear" in a close case.
RESULT_IN_WORDS = (
    ("result:clearly_reached", "The chance was clearly above the chance needed."),
    ("result:just_reached", "The chance was high enough, but the result is uncertain."),
    ("result:just_below", "The chance was not high enough, but the result is uncertain."),
    ("result:clearly_below", "The chance was clearly below the chance needed."),
)

TASK = """\
You will receive a JSON object of facts that were computed and classified by code.
Your job is only to phrase them. You do not calculate, compare or judge anything yourself."""


def common_rules(case: Case) -> str:
    """The rules for every audience."""
    return case.lines(
        """\
- Use only numbers that appear in the facts, as digits, exactly as given. Do not round,
  add, subtract or otherwise compute new numbers, and never write how many percentage
  points lie between two chances.""",
        ("signal", """\
- Say in plain words that a signal was raised."""),
        ("level_reached", """\
- Say at which level the signal was raised: the name in signal.level, followed by the word
  level. Name no other level as the level of the signal."""),
        ("no_signal", """\
- Say in plain words that no signal was raised."""),
        ("level_not_reached", """\
- The chance is for the level in chance.level, the one closest to being reached. Name it,
  and say that it was not reached."""),
        ("not_judged", """\
- Say in plain words that it could not be judged whether there is a signal, because no
  outbreak threshold could be computed. Do not say that a signal was raised, and do not
  say that none was. Give no chance."""),
        ("judged", """\
- Give both percentages: chance.percent is the chance the model gives, and
  chance.needed_percent is the chance needed for a signal. Write each with a percent sign
  and never swap them.
- The word threshold is only for the outbreak threshold, which is a number of cases. Never
  call the chance needed a threshold: write the chance needed."""),
        ("all_samples", """\
- A chance this high means that all of the model's forecast samples are above the outbreak
  threshold. It does not make an outbreak certain. Write it as the chance the model gives."""),
        ("no_samples", """\
- A chance this low means that none of the model's forecast samples are above the outbreak
  threshold. It does not make an outbreak impossible. Write it as the chance the model gives,
  with its number, and not as no chance at all."""),
        ("margin:just_reached", """\
- just_reached: say that the chance was high enough, but that the result is uncertain."""),
        ("margin:clearly_reached", """\
- clearly_reached: say that the chance was clearly above the chance needed."""),
        ("margin:just_below", """\
- just_below: say that the chance was not high enough, but that the result is uncertain."""),
        ("margin:clearly_below", """\
- clearly_below: say that the chance was clearly below the chance needed."""),
        ("signal", """\
- A signal is a warning, not a confirmed outbreak. Never write that an outbreak is
  certain, confirmed, expected or already happening, or that one will happen."""),
        ("no_signal", """\
- No signal does not mean that the place is safe: an outbreak can still happen. Never write
  that there is no risk or that no outbreak will happen."""),
        ("not_judged", """\
- Not judged says nothing about the risk, in either direction. Never write that the place
  is safe or that an outbreak is coming."""),
        """\
- Name the place exactly as in the facts, and no other place or country.""",
        ("monthly", """\
- Write the period as in the facts, or as the name of that month and the year. Name no
  other month or year."""),
        ("weekly", """\
- Write the period as in the facts, or as that week number and the year. Name no other
  week, month or year."""),
        """\
- Do not say why the chance is high or low: the facts give no causes. Name no weather,
  behaviour or other cause.
- Do not give advice or say what anyone should do.
- Never write a number of cases. The facts do not have one.
- The codes in "caveats" are turned into fixed sentences by code and added to your reply
  separately. Do not write a "caveats" field, do not contradict them, and do not write
  limitations of your own: only the ones the JSON structure below asks for.
- Write plain, full sentences. Never copy field names or codes with underscores into the
  text, and never write lists of "name: value" pairs.
- Write signal, never "alert" in any form. Write the model, never "system", for what made
  the forecast. Write years of past data, never "baseline".""",
    )


# The caveat codes the model can see. zero_threshold is not here on purpose: it is in
# caveats_code_only, and the model must not know of it.
_CAVEATS = {
    "signal_not_outbreak": "the signal is a warning, not a confirmed outbreak",
    "no_signal_not_safe": "an outbreak can still happen without a signal",
    "not_judged": "no outbreak threshold could be computed, so nothing was judged",
    "near_limit": "the result is uncertain: a somewhat different forecast could have given\n  another result",
    "short_baseline": "the threshold comes from few years of past data, so it is less reliable",
    "level_not_judged": "another level of the signal policy has no threshold",
    "backtest_signal": "this comes from a test on past data, not from a live forecast",
    "default_policy": "the signal policy is a default, not one the country has set",
    "thresholds_unvalidated": "the limit between a clear and an uncertain result is provisional",
}


def fact_glossary(case: Case) -> str:
    """How to read the facts every audience gets."""
    return case.lines(
        "How to read the facts (these are definitions, not facts themselves):",
        """\
- model: the name and version of the model that made the forecast.
- forecast: the place, the period the forecast is about, and the horizon (how many periods
  ahead that is).""",
        ("signal", "- signal: raised is true, so the forecast raised a signal for this place and period."),
        ("no_signal", "- signal: raised is false, so the forecast raised no signal for this place and period."),
        ("not_judged", """\
- signal: raised is null, so it could not be judged whether there is a signal. chance is
  null for the same reason."""),
        ("level_reached", """\
- signal.level: the name of the level the signal was raised at. chance.level is the same."""),
        ("level_not_reached", """\
- chance.level: the name of the level the chance is about, the one closest to being
  reached. It was not reached."""),
        ("judged", """\
- chance: percent is the chance the model gives that the cases go above the outbreak
  threshold. needed_percent is the chance the signal policy asks for. margin is how clear
  the result is, already judged by code. The number of forecast samples counts too, so do
  not judge it from the two percentages."""),
        ("judged", """\
- threshold_rule: how the outbreak threshold was set. The outbreak threshold is the number
  of cases that counts as more than normal for this place and time of year."""),
        ("rule_without_threshold", """\
- threshold_rule: the method the signal policy uses for an outbreak threshold. Here it could
  not give one."""),
        ("no_rule", """\
- threshold_rule: null, because no level of the signal policy could be judged and each level
  has its own method."""),
        ("not_judged", """\
- An outbreak threshold is the number of cases that counts as more than normal for a place
  and time of year."""),
        *((f"caveat:{code}", f"- caveat {code}: {meaning}.") for code, meaning in _CAVEATS.items()),
    )


def threshold_rules(case: Case) -> str:
    """How to state the threshold rule. Not for the decision maker: code states it there.

    The wording is true for every setting: a percentile need not be high, and the number of
    standard deviations can be nothing at all."""
    return case.lines(
        ("set_with:percentile", """\
- Say that the outbreak threshold was set with the percentile method, from the cases
  reported at the same time of year in past years."""),
        ("set_with:seasonal", """\
- Say that the outbreak threshold was set with the seasonal method, from the average number
  of cases at the same time of year in past years."""),
        ("set_with:c_sum", """\
- Say that the outbreak threshold was set with the C-SUM method, from the average number of
  cases at the same time of year, and just before and after it, in past years."""),
        ("not_set_with:percentile", """\
- Say that the signal policy uses the percentile method, which needs the cases reported at
  the same time of year in past years."""),
        ("not_set_with:seasonal", """\
- Say that the signal policy uses the seasonal method, which needs the average number of
  cases at the same time of year in past years."""),
        ("not_set_with:c_sum", """\
- Say that the signal policy uses the C-SUM method, which needs the average number of cases
  at the same time of year, and just before and after it, in past years."""),
        ("not_judged", """\
- There is no outbreak threshold here. Do not say that one was set, or what it is based on."""),
        ("no_rule", """\
- The facts do not give the method. Name no method, and say nothing about how many years of
  past data there were."""),
        ("years", """\
- Say how many years of past data the threshold is based on (baseline_years_used)."""),
        ("all_years", """\
- baseline_years_requested is null: the method uses all the years there are. Do not say
  that a number of years was requested."""),
        ("fewer_years", """\
- Fewer years were used than requested. Give both numbers in one sentence: first the years
  used, then the years requested (baseline_years_requested)."""),
        ("all_usable_years", """\
- No past data is missing: at this time of year the method cannot use every year that was
  requested. Do not write how many years were requested, or that there were too few."""),
        ("too_few_years", """\
- Say how many years of past data there were (baseline_years_used), and that this was not
  enough to compute an outbreak threshold."""),
        ("no_years", """\
- Say that there were no usable years of past data for this place and time of year, so the
  method could not be applied."""),
    )
