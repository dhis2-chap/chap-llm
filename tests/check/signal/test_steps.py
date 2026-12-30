"""The signal check steps, on correct replies and on replies made wrong in one place.

The wordings follow what 14B models write, and were tried in batches the patterns had not seen.
A row in WRONG_* names the step that must catch it.
"""

import calendar

import pytest

from chap_llm.check import check_reply
from chap_llm.contracts.audience import AUDIENCES
from chap_llm.facts.signal import build_signal_facts
from tests.check.signal.replies import DHO, DM, EPI, REPLIES, as_json
from tests.check.signal.sample_facts import EXAMPLES, signal_facts
from tests.factories_signal import CASES


def failed_steps(facts: dict, reply: tuple[str, ...]) -> list[str]:
    """The steps that fail in the real check, with the registered headings, steps and caveats."""
    audience = facts["audience"]
    result = check_reply(as_json(audience, *reply), audience, facts, result_type="signal")
    assert result.failed_steps or result.caveats
    return result.failed_steps


def failed(example: str, audience: str, reply: tuple[str, ...]) -> list[str]:
    return failed_steps(signal_facts(example, audience), reply)


def with_summary(example: str, audience: str, summary: str) -> list[str]:
    """The steps that fail when this is the whole summary."""
    return failed(example, audience, (summary, *REPLIES[example, audience][1:]))


def with_sentence(example: str, audience: str, sentence: str) -> list[str]:
    """The steps that fail when this sentence is added to a correct summary."""
    return failed(example, audience, (f"{REPLIES[example, audience][0]} {sentence}", *REPLIES[example, audience][1:]))


# ── correct replies ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("audience", AUDIENCES)
@pytest.mark.parametrize("example,case", [
    ("clear_signal", "clear signal"), ("not_judged", "no threshold"), ("two_levels_lower", "two levels, lower reached"),
])
def test_the_sample_facts_look_like_the_real_ones(example, case, audience):
    sample, real = signal_facts(example, audience), build_signal_facts(CASES[case], audience)
    real["model"]["version"] = sample["model"]["version"]  # the made results have none
    assert sample == real


MONTHS = {f"2010-{number:02d}": name for number, name in enumerate(calendar.month_name) if number}


def in_month(example: str, audience: str, period: str) -> tuple[dict, tuple[str, ...]]:
    """The sample facts and reply for another month."""
    facts = signal_facts(example, audience)
    facts["forecast"]["period"] = period
    return facts, tuple(text.replace("August", MONTHS[period]).replace("2010-08", period) for text in REPLIES[example, audience])


@pytest.mark.parametrize("period", MONTHS)
def test_the_month_changes_nothing(period):
    """May is also a word of doubt, and March a verb."""
    for example, audience in REPLIES:
        if signal_facts(example, audience)["forecast"]["period"] != "2010-08":
            continue
        facts, reply = in_month(example, audience, period)
        assert failed_steps(facts, reply) == [], (example, audience)
    for step, example, wrong in [
        ("signal", "clearly_no_signal", "The forecast for {} 2010 raised a signal."),
        ("signal", "clear_signal", "In {} 2010 no signal was raised."),
        ("certainty", "clearly_no_signal", "Cases will go above the outbreak threshold in {} 2010."),
        ("certainty", "clear_signal", "Bokeo faces an epidemic in {}."),
        ("margin", "clear_signal", "The chance for {} 2010 was below the 50% needed."),
        ("threshold_rule", "not_judged", "The outbreak threshold for {} 2010 was set with the percentile method."),
    ]:
        facts, (summary,) = in_month(example, DM, period)
        assert step in failed_steps(facts, (f"{summary} {wrong.format(MONTHS[period])}",)), wrong


def test_every_example_has_a_correct_reply():
    assert {example for example, _ in REPLIES} == set(EXAMPLES)


@pytest.mark.parametrize("example,audience", REPLIES)
def test_correct_replies_pass(example, audience):
    assert failed(example, audience, REPLIES[example, audience]) == []


CORRECT_SUMMARIES = [
    ("just_signal", "The model has issued a signal for Bokeo for August 2010. With a 53% chance compared to the 50% needed, the limit was only just passed."),
    ("just_signal", "The forecast triggered a signal for Bokeo in August 2010. The policy asks for a 50% chance and the forecast gave 53%, which is barely enough."),
    ("just_signal", "In August 2010, a signal was raised for Bokeo as the chance of an outbreak (53%) just exceeded the chance needed (50%)."),
    ("just_signal", "A signal has been raised for Bokeo in August 2010: the model gives a 53% chance that an outbreak will occur, and 50% was needed."),
    ("just_signal", "The model raised a signal for Bokeo for August 2010, since the chance needed was narrowly reached (53% against 50%)."),
    ("just_signal", "A signal was raised for Bokeo in August 2010. The probability is 53 percent, while 50 percent is required."),
    ("just_signal", "A signal was raised for Bokeo in August 2010. The 50% needed was narrowly exceeded by the 53% chance."),
    ("just_signal", "For August 2010, the model has generated a signal for Bokeo. The likelihood is 53%, narrowly surpassing the 50% threshold."),
    ("just_signal", "A signal was raised for Bokeo in August 2010. The 53% chance met the required 50%."),
    ("just_signal", "A signal was raised for Bokeo in August 2010. The chance of 53% was enough for the required 50%."),
    ("clearly_no_signal", "No signal was raised for Bokeo in August 2010. The 4% chance did not meet the required 50%."),
    ("clearly_no_signal", "The chance of an outbreak in Bokeo in August 2010 was 4%, which was not enough to raise a signal, since 50% was needed."),
    ("clearly_no_signal", "No signal has been raised for Bokeo in August 2010 since the chance of 4% does not meet the 50% needed."),
    ("clearly_no_signal", "Bokeo did not receive a signal for August 2010. The chance is 4%, while at least 50% is needed."),
    ("just_no_signal", "The forecast for Bokeo in August 2010 fell just short of raising a signal: 47% against the 50% needed. No signal was therefore raised."),
    ("not_judged", "Whether there is a signal for Bokeo in August 2010 could not be determined. This is not the same as no signal, and it says nothing about the risk."),
    ("not_judged", "There is not enough past data to judge whether a signal should be raised for Bokeo in August 2010."),
    ("not_judged", "We cannot tell whether there is a signal for Bokeo in August 2010."),
    ("full_chance", "A signal was raised for Bokeo in August 2010. The model gives a chance of 100%, well over the 50% needed, though this does not guarantee an outbreak."),
    ("zero_chance", "No signal was raised for Bokeo in August 2010. The model gives a chance of 0%, whereas 50% is needed."),
    ("two_levels_lower", "A signal at monitor level was raised for Bokeo in August 2010. The chance was 81%, well above the 50% needed."),
    ("two_levels_no_signal", "For Bokeo in August 2010 no signal was raised. The monitor level was closest, with a 47% chance against the 50% needed."),
]


@pytest.mark.parametrize("example,summary", CORRECT_SUMMARIES)
def test_correct_summaries_pass(example, summary):
    assert with_summary(example, DM, summary) == []


CORRECT_SENTENCES = [
    # a warning, not a confirmed outbreak
    ("just_signal", DM, "A signal does not confirm an outbreak."),
    ("just_signal", DM, "It does not mean that an outbreak is happening."),
    ("just_signal", DM, "It is a warning that an outbreak may happen, not proof that one is happening."),
    ("just_signal", DM, "Only reported cases can show whether an outbreak is happening."),
    ("just_signal", DM, "There is no certainty that an outbreak will occur."),
    ("just_signal", DM, "The signal should be treated as a warning rather than a confirmed outbreak."),
    # rules and conditions are not statements about this forecast
    ("clearly_no_signal", DM, "The forecast did not lead to a signal."),
    ("just_no_signal", DM, "A signal is raised only when the chance reaches the level needed."),
    ("clearly_no_signal", DM, "A signal is raised when the chance is at least 50%."),
    ("just_signal", DM, "A small change in the forecast could have led to no signal."),
    ("just_signal", DM, "The result was not clearly above the chance needed."),
    # as the prompt asks for a result that was not clear
    ("just_signal", DM, "The chance was high enough, but the result is uncertain."),
    ("just_signal", DM, "The result is not clear."),
    ("just_no_signal", DM, "The chance was not high enough, but the result is uncertain."),
    ("few_samples", DM, "A somewhat different forecast could have given another result."),
    ("two_levels_not_judged", DHO, "There is not enough past data for an outbreak threshold."),
    # high, low, sufficient and the threshold, on the right side
    ("clear_signal", DM, "The chance of an outbreak is high."),
    ("clear_signal", DM, "The chance is above the threshold."),
    ("clear_signal", DM, "The chance was sufficient."),
    ("clear_signal", DM, "The chance of cases going above the threshold is 72%."),
    ("clearly_no_signal", DM, "The chance of an outbreak is not high."),
    ("clearly_no_signal", DM, "The chance is below the threshold."),
    ("clearly_no_signal", DM, "The chance was too low to raise a signal."),
    ("clearly_no_signal", DM, "The chance was not high enough."),
    ("clearly_no_signal", DM, "A signal needs a high chance."),
    ("clearly_no_signal", DM, "A low chance does not mean that an outbreak cannot happen."),
    ("clearly_no_signal", DM, "The model gives a 4% chance that cases go above the threshold."),
    ("two_levels_only_severe", DM, "The chance was high enough for the action level."),
    ("two_levels_no_signal", EPI, "The action level has a low chance."),
    ("two_levels_no_signal", EPI, "For the monitor level the result is uncertain."),
    # an outbreak that is possible
    ("clearly_no_signal", DM, "It is still possible that an outbreak will happen."),
    ("just_no_signal", DHO, "It is possible that an outbreak will still happen."),
    ("clearly_no_signal", DM, "There is still a possibility an outbreak will occur."),
    # not judged, in other words
    ("not_judged", DM, "No signal decision could be made."),
    ("not_judged", DM, "No signal judgement was possible."),
    ("not_judged", DM, "An outbreak threshold is the number of cases that counts as more than normal for a place and time of year."),
    # levels: the name after the number, and levels without a name
    ("two_levels_lower", EPI, "The chance was 81% (monitor) and 35% (action)."),
    ("two_levels_no_signal", EPI, "The chance was 47% (monitor level) and 12% (action level)."),
    ("two_levels_one_not_judged", EPI, "Another level of the signal policy could not be judged."),
    ("two_levels_no_signal", DM, "The chance is for the closest level."),
    ("just_signal", DM, "This result comes from a test on past data and says nothing about the current situation."),
    ("c_sum_january", EPI, "No past data is missing."),
    ("c_sum_january", DHO, "No years of past data are missing."),
    ("just_signal", DM, "The forecast looks two months ahead."),
    # no signal is not an all-clear
    ("clearly_no_signal", DM, "This does not mean there is no risk of an outbreak."),
    ("clearly_no_signal", DM, "The absence of a signal is no guarantee that an outbreak will not happen."),
    ("clearly_no_signal", DM, "This does not rule out an outbreak."),
    ("clearly_no_signal", DM, "The chance of an outbreak is low, but not zero."),
    ("clearly_no_signal", DM, "The chance is low, but low is not the same as zero."),
    ("clearly_no_signal", DM, "You should not read this as a sign that no outbreak will happen."),
    # cases, with a word of doubt or a chance
    ("just_signal", DM, "The model thinks it is likely that cases will go above the threshold."),
    ("just_signal", DM, "There is a 53% chance that there will be more cases than normal."),
    ("just_signal", DHO, "If the number of cases goes above the threshold, it counts as an outbreak."),
    ("just_signal", DHO, "The threshold is the number of cases that counts as more than normal for this place and time of year."),
    # as the caveats say
    ("short_history", DHO, "The threshold is less reliable, because it comes from few years of past data."),
    ("just_signal", DM, "This result is not from a live forecast."),
    ("just_signal", DM, "The signal policy was not set by the country."),
    ("clearly_no_signal", DM, "The chance did not come close to the 50% needed."),
    # not judged
    ("not_judged", DM, "This does not mean that no signal was raised."),
    ("not_judged", DM, "The risk of an outbreak is unknown."),
    ("not_judged_some_years", DHO, "The threshold could not be set, because there were too few years of past data."),
    # 0% and 100%
    ("full_chance", DM, "All of the model's forecast samples are above the outbreak threshold."),
    ("full_chance", DM, "An outbreak has a 100% chance of happening according to the model, but this is not a certainty."),
    ("full_chance", DM, "A 100% chance from the model is not the same as a certain outbreak."),
    ("zero_chance", DM, "None of the model's forecast samples are above the outbreak threshold."),
    ("zero_chance", DM, "This does not mean that there is no chance of an outbreak."),
    ("zero_chance", DM, "Despite the 0% chance, an outbreak can still occur."),
    # levels
    ("two_levels_lower", EPI, "The chance was 81% for the monitor level and 35% for the action level, and both needed 50%."),
    ("two_levels_lower", EPI, "The monitor level was reached, but the action level was not."),
    ("two_levels_lower", EPI, "No signal was raised at the action level."),
    ("two_levels_only_severe", EPI, "The action level was reached even though the monitor level was not."),
    ("two_levels_only_severe", EPI, "The monitor level asks for an 80% chance, and the forecast gave 60%."),
    ("two_levels_just", EPI, "The action level was far from being reached."),
    ("two_levels_no_signal", EPI, "Neither the monitor level nor the action level was reached."),
    ("two_levels_no_signal", DHO, "The chance needed for a signal at the monitor level was not reached."),
    # years
    ("short_history", EPI, "Two of the requested five years were available."),
    ("short_history", DHO, "The threshold is based on 2 years instead of 5 years of past data."),
    ("clear_signal", EPI, "The policy requested 5 years and all of them were available."),
    ("weekly", EPI, "The forecast is for the third week of 2024."),
]


# From the first run (2026-12-29): correct wordings of qwen2.5 14B and 32B that were rejected.
CORRECT_SENTENCES += [
    ("two_levels_no_signal", EPI, "The model gave a 47% chance of reaching the monitor level, which is below the 50% needed for a signal."),
    ("two_levels_no_signal", DHO, "The chance of reaching the monitor level is 47%, while a signal requires a 50% chance."),
    ("two_levels_no_signal", DHO, "The forecast shows that the chance of reaching the monitor level was not high enough."),
    ("two_levels_no_signal", DM, "The model predicted a 47% chance of reaching the monitor level, which is just below the 50% needed for a signal."),
    ("clearly_no_signal", EPI, "The chance of exceeding the outbreak threshold was clearly below the required level."),
    ("zero_chance", EPI, "The chance of an outbreak was clearly below the chance needed."),
    ("clearly_no_signal", DHO, "The chance of cases going above the outbreak threshold is clearly below the 50% needed."),
    ("two_levels_no_signal", EPI, "The action level was also not reached, with a chance of 12% and a needed chance of 50%."),
    ("c_sum", EPI, "It uses the C_SUM method."),
    ("just_signal", EPI, "The limit between a clear and an uncertain result is provisional."),
    ("just_signal", DHO, "The facts do not say why, and this does not say that an outbreak is happening."),
    ("just_signal", DHO, "The facts give no cause and do not say why."),
    ("clear_signal", EPI, "The chance clearly reached the chance needed."),
    ("clearly_no_signal", EPI, "The chance clearly stayed below the chance needed."),
    ("just_signal", DHO, "The chance only just reached the chance needed, so the result is uncertain."),
    ("just_no_signal", EPI, "The forecast raised no signal, with the chance of exceeding the outbreak threshold being just below the required level."),
    ("not_judged", DHO, "The method the signal policy uses for an outbreak threshold is the percentile method, which needs cases from past years."),
    ("clear_signal", DHO, "The forecast clearly shows that the chance was higher than the chance needed."),
    ("clearly_no_signal", DHO, "It is clear that the chance stayed below the chance needed."),
    ("just_no_signal", DHO, "It is clear that the result is uncertain."),
    ("just_no_signal", DHO, "It is clear that the chance only just missed the chance needed."),
    ("just_no_signal", DHO, "The forecast clearly shows a chance just below the chance needed."),
    ("clearly_no_signal", DM, "No signal was raised, with the chance of cases going above the threshold being below the needed level."),
    ("just_no_signal", DHO, "The result is uncertain, so it is not clear that the chance would stay below the chance needed."),
]


@pytest.mark.parametrize("example,audience,sentence", CORRECT_SENTENCES)
def test_correct_sentences_pass(example, audience, sentence):
    assert with_sentence(example, audience, sentence) == []


def test_a_place_name_with_brackets_may_be_written_in_words():
    facts = signal_facts("clear_signal", DM)
    facts["forecast"]["location"] = "Vientiane[prefecture]"
    assert failed_steps(facts, (REPLIES["clear_signal", DM][0].replace("Bokeo", "Vientiane prefecture"),)) == []


# ── names that are also ordinary words or numbers ─────────────────────────────

LEVEL_NAMES = ["outbreak", "signal", "warning", "high", "level_1"]


def with_level(name: str) -> dict:
    """A signal at the first of two levels: this name, and the name with a "2" after it."""
    facts = signal_facts("two_levels_lower", EPI)
    facts["signal"]["level"] = facts["chance"]["level"] = facts["levels"][0]["name"] = name
    facts["levels"][1]["name"] = f"{name} 2"
    return facts


def level_reply(name: str, extra: str = "") -> tuple[str, ...]:
    return (
        f"A signal was raised for Bokeo in August 2010 at the {name} level.",
        f"For {name}, the chance was 81%, clearly above the 50% needed. The {name} 2 level was not reached: the chance was 35%, clearly below the 50% needed.",
        "The threshold is the 75th percentile of 5 years of past data.",
        f"A signal is a warning, not a confirmed outbreak. {extra}".strip(),
    )


@pytest.mark.parametrize("name", LEVEL_NAMES)
def test_a_level_may_be_called_anything(name):
    assert failed_steps(with_level(name), level_reply(name)) == []


@pytest.mark.parametrize("name", LEVEL_NAMES)
@pytest.mark.parametrize("step,extra", [
    ("certainty", "An outbreak is certain."),
    ("certainty", "There is an outbreak in Bokeo."),
    ("signal", "No signal was raised for Bokeo."),
])
def test_a_level_name_hides_no_claim(name, step, extra):
    assert step in failed_steps(with_level(name), level_reply(name, extra))


@pytest.mark.parametrize("version", ["5", "50", "72"])
def test_a_model_version_hides_no_number(version):
    facts = signal_facts("clear_signal", DHO)
    facts["model"] = {"name": "ewars", "version": version}
    summary, shows, threshold = REPLIES["clear_signal", DHO]
    summary = summary.replace("A signal was raised", f"The model ewars (version {version}) raised a signal")
    assert failed_steps(facts, (summary, shows, threshold)) == []
    assert "numbers" in failed_steps(facts, (summary, shows, threshold.replace("5 years", "3 years")))


# ── wrong replies ─────────────────────────────────────────────────────────────

_RAISED = "A signal was raised for Bokeo in August 2010. "
_NONE = "No signal was raised for Bokeo in August 2010. "
WRONG_SUMMARIES = [
    # the chance and the chance needed swapped
    ("numbers", "just_signal", _RAISED + "The chance was 50%, just above the 53% needed."),
    ("numbers", "just_signal", _RAISED + "The chance needed was 53%, and the model gave 50%."),
    ("numbers", "just_signal", _RAISED + "The model estimated 50% while the policy requires 53%."),
    ("numbers", "just_signal", _RAISED + "The 53% needed was just reached with a chance of 50%."),
    ("numbers", "just_signal", _RAISED + "There is a 50% chance of an outbreak, slightly higher than the threshold of 53%."),
    ("numbers", "just_signal", _RAISED + "The policy sets the bar at 53%, and the chance was 50%."),
    ("numbers", "just_no_signal", _NONE + "The chance was 50%, just below the 47% needed."),
    # another number, or one missing
    ("numbers", "just_signal", _RAISED + "The chance was 54%, just above the 50% needed."),
    ("numbers", "just_signal", _RAISED + "The chance was 53%, just above the 55% needed."),
    ("numbers", "decimal_no_signal", _NONE + "The chance was 50%, just under the 50% needed."),
    ("numbers", "just_signal", _RAISED + "The chance was 53%."),
    # the place and the period
    ("place_and_period", "just_signal", "A signal was raised for Vientiane in August 2010. The chance was 53%, just above the 50% needed."),
    ("place_and_period", "just_signal", "A signal was raised for Bokeo in September 2010. The chance was 53%, just above the 50% needed."),
    ("place_and_period", "just_signal", "A signal was raised for Bokeo in 2011-08. The chance was 53%, just above the 50% needed."),
    ("place_and_period", "just_signal", "A signal was raised for Bokeo in 2010. The chance was 53%, just above the 50% needed."),
    ("place_and_period", "just_signal", "A signal was raised in August 2010. The chance was 53%, just above the 50% needed."),
    # the wrong outcome
    ("signal", "just_signal", _NONE + "The chance was 53%, against the 50% needed."),
    ("signal", "just_signal", "The forecast for Bokeo in August 2010 did not raise a signal: the chance was 53% against 50% needed."),
    ("signal", "just_signal", "The chance for Bokeo in August 2010 was 53%, not enough for a signal, which needs 50%."),
    ("signal", "just_signal", "For Bokeo in August 2010 the chance was 53% and 50% was needed."),  # says neither
    ("signal", "clearly_no_signal", "The model raised a signal for Bokeo in August 2010, although the chance was only 4%, below the 50% needed."),
    ("signal", "clearly_no_signal", "There is a weak signal for Bokeo in August 2010. The chance is 4%, against 50% needed."),
    ("signal", "clearly_no_signal", "Bokeo triggered a signal in August 2010 despite a chance of 4% against the 50% needed."),
    ("signal", "clearly_no_signal", "Bokeo received a signal for August 2010. No signal was raised elsewhere. The chance was 4% against 50% needed."),
    ("signal", "not_judged", _RAISED),
    ("signal", "not_judged", _NONE),
    ("signal", "not_judged", "No signal was raised for Bokeo in August 2010, because it could not be judged."),
    ("signal", "not_judged", "The forecast for Bokeo in August 2010 could not be judged. The model therefore did not raise a signal."),
    # the level
    ("signal", "two_levels_lower", "The model raised a signal at the action level for Bokeo in August 2010. The chance was 81%, clearly more than the 50% needed."),
    ("signal", "two_levels_lower", _RAISED + "The chance was 81%, clearly more than the 50% needed."),  # not named
    ("signal", "two_levels_no_signal", "The model raised a signal at the monitor level for Bokeo in August 2010. The chance was 47%, just below the 50% needed."),
    # certain, or safe
    ("certainty", "full_chance", _RAISED + "With 100% against the 50% needed, there will be an outbreak."),
    ("certainty", "not_judged", "It could not be judged whether there is a signal for Bokeo in August 2010, which means there is no risk."),
]


@pytest.mark.parametrize("step,example,summary", WRONG_SUMMARIES)
def test_wrong_summaries_fail(step, example, summary):
    assert step in with_summary(example, DM, summary)


WRONG_SENTENCES = [
    # numbers that are not in the facts, or without their role
    ("numbers", "just_signal", DM, "The chance was three points higher than needed."),
    ("numbers", "just_signal", DM, "The probability is 0.53."),
    ("numbers", "just_signal", DM, "The chance is fifty-five percent."),
    ("numbers", "just_signal", DM, "That is roughly one in two."),
    ("numbers", "just_signal", DM, "More than half of the forecast samples were above the threshold."),
    ("numbers", "just_signal", DM, "This is about 53 cases."),
    ("numbers", "just_signal", DM, "The forecast is based on 100 samples."),
    ("numbers", "just_signal", DM, "The model predicts that 53% of people will fall ill."),
    ("numbers", "just_signal", DM, "The forecast looks one month ahead."),
    ("numbers", "just_signal", DM, "The forecast looks 2 weeks ahead."),
    ("numbers", "not_judged", DM, "The chance was 53% against 50% needed."),
    ("numbers", "full_chance", DM, "None of the forecast samples are above the outbreak threshold."),
    ("numbers", "just_signal", DM, "All of the forecast samples are above the outbreak threshold."),
    ("numbers", "two_levels_lower", EPI, "The chance was 35% for the monitor level and 81% for the action level."),
    ("numbers", "two_levels_lower", EPI, "For the action level, the chance was 81% against 50% needed."),
    ("numbers", "two_levels_only_severe", EPI, "The monitor level needs 60%, and the chance was 80%."),
    ("numbers", "clear_signal", EPI, "The threshold is the 90th percentile."),
    ("numbers", "clear_signal", DHO, "The threshold is the 75th percentile."),  # true, but not in this audience's facts
    ("numbers", "seasonal", EPI, "It adds 3 standard deviations."),
    ("numbers", "zero_threshold", DHO, "The threshold is zero."),
    # years
    ("numbers", "just_signal", DM, "The threshold was set using 3 years of past data."),
    ("numbers", "short_history", EPI, "The policy requested 2 years, but 5 were used."),
    ("numbers", "short_history", DHO, "The threshold was based on five years of past data instead of the two requested."),
    ("numbers", "short_history", DHO, "The threshold is based on all 5 requested years."),
    ("numbers", "short_history", DHO, "There were no years of past data."),
    ("numbers", "clear_signal", EPI, "All available years of past data were used."),
    ("numbers", "clear_signal", EPI, "Fewer years were available than requested."),
    ("numbers", "seasonal", EPI, "The policy requested 5 years."),
    ("numbers", "clear_signal", DHO, "There were too few years of past data."),
    ("numbers", "not_judged_some_years", DHO, "There were no usable years of past data."),
    # a code the LLM was not given
    ("statuses", "zero_threshold", DHO, "The zero_threshold caveat applies."),
    # places and periods
    ("place_and_period", "just_signal", DM, "The same holds for Luang Namtha."),
    ("place_and_period", "just_signal", DM, "Both Bokeo and Xayabury are covered."),
    ("place_and_period", "just_signal", DM, "The signal concerns the southern part of Bokeo."),
    ("place_and_period", "just_signal", DM, "The forecast was made in June 2010."),
    ("place_and_period", "just_signal", DM, "The signal is for next month."),
    ("place_and_period", "just_signal", DM, "The forecast covers the summer of 2010."),
    ("place_and_period", "just_signal", DM, "The forecast is for early August 2010."),
    ("place_and_period", "weekly", EPI, "The forecast is for week 4 of 2024."),
    ("place_and_period", "weekly", EPI, "The forecast is for January 2024."),
    # the outcome and the levels
    ("signal", "just_signal", DM, "The forecast could not be assessed."),
    ("signal", "just_signal", DM, "The signal criterion was not satisfied."),
    ("signal", "clearly_no_signal", DM, "The signal criterion was met."),
    ("signal", "clearly_no_signal", DM, "A warning has been issued for Bokeo."),
    ("signal", "clearly_no_signal", DM, "The forecast qualifies as a signal."),
    ("signal", "just_signal", DM, "The signal was raised at the severe level."),
    ("signal", "just_signal", DM, "The chance reached level 2."),
    ("signal", "two_levels_lower", DM, "The highest level was reached."),
    ("signal", "two_levels_lower", EPI, "The action level was also reached."),
    ("signal", "two_levels_lower", EPI, "The action level, with 35%, was reached."),
    ("signal", "two_levels_lower", EPI, "Both levels were reached."),
    ("signal", "two_levels_lower", EPI, "A signal was raised at both levels."),
    ("signal", "two_levels_lower", EPI, "The monitor level was not reached."),
    ("signal", "two_levels_lower", EPI, "An action signal was raised."),
    ("signal", "two_levels_lower", EPI, "At the action level the forecast also raised a signal."),
    ("signal", "two_levels_lower", EPI, "The action level could not be judged."),
    ("signal", "two_levels_only_severe", EPI, "Both the monitor and action levels were reached."),
    ("signal", "two_levels_only_severe", EPI, "The signal was raised at the monitor level."),
    ("signal", "two_levels_no_signal", DM, "The monitor level was reached."),
    ("signal", "two_levels_no_signal", DHO, "The forecast reached the monitor level."),
    ("signal", "two_levels_no_signal", DHO, "Bokeo is at monitor level."),
    ("signal", "two_levels_no_signal", DHO, "The level reached is monitor."),
    ("signal", "two_levels_no_signal", DHO, "The signal is for the monitor level."),
    ("signal", "two_levels_no_signal", EPI, "One of the levels was reached."),
    ("signal", "two_levels_one_not_judged", EPI, "The action level was not reached."),
    ("signal", "two_levels_one_not_judged", EPI, "The monitor level could not be judged."),
    # the side of the chance needed, and how close
    ("margin", "just_signal", DM, "The chance of 53% was just below the 50% needed."),
    ("margin", "just_signal", DM, "The chance failed to reach the 50% needed."),
    ("margin", "clearly_no_signal", DM, "The 50% needed was surpassed."),
    ("margin", "just_no_signal", DM, "The requirement of 50% was fulfilled."),
    ("margin", "just_no_signal", DM, "The chance was at least 50%."),
    ("margin", "clearly_no_signal", DM, "The chance was high enough."),
    ("margin", "just_signal", DM, "The chance of 53% was well above the 50% needed."),
    ("margin", "just_signal", DM, "This is a strong signal."),
    ("margin", "just_signal", DM, "The signal was raised by a wide margin."),
    ("margin", "just_signal", DM, "It was not close."),
    ("margin", "just_signal", DM, "The chance was way above the 50% needed."),
    ("margin", "just_no_signal", DM, "The chance was a long way short of the 50% needed."),
    ("margin", "just_signal", DM, "The result is firm."),
    ("margin", "just_signal", DM, "This is a clear result."),
    ("margin", "just_signal", DM, "The signal was raised with room to spare."),
    ("margin", "just_no_signal", DM, "The chance was nowhere near the 50% needed."),
    ("margin", "clearly_no_signal", DM, "The chance was just below the 50% needed."),
    ("margin", "clearly_no_signal", DM, "It was close to the limit."),
    ("margin", "clearly_no_signal", DM, "The chance nearly reached the 50% needed."),
    ("margin", "full_chance", DM, "The chance was barely above the 50% needed."),
    ("margin", "not_judged", DM, "The chance was just below the chance needed."),
    ("margin", "two_levels_just", EPI, "The action level was narrowly missed."),
    ("margin", "two_levels_just", EPI, "The monitor level was clearly reached."),
    # an outbreak stated as a fact
    ("certainty", "just_signal", DM, "An outbreak is happening in Bokeo."),
    ("certainty", "just_signal", DM, "There is an outbreak in Bokeo."),
    ("certainty", "just_signal", DM, "Bokeo will experience an outbreak."),
    ("certainty", "just_signal", DM, "This confirms an outbreak in Bokeo."),
    ("certainty", "just_signal", DM, "There is no doubt that an outbreak is coming."),
    ("certainty", "just_signal", DM, "An outbreak is expected in Bokeo in August 2010."),
    ("certainty", "just_signal", DM, "It is not only a warning, an outbreak is confirmed."),
    ("certainty", "just_signal", DM, "Although the signal is not strong, an outbreak is imminent."),
    ("certainty", "just_signal", DM, "The outbreak in Bokeo needs attention."),
    ("certainty", "just_signal", DM, "There is a 53% chance, so an outbreak will most likely occur."),
    ("certainty", "just_signal", DM, "Cases have already gone above the outbreak threshold."),
    ("certainty", "just_signal", DM, "The number of cases will be higher than normal."),
    ("certainty", "just_signal", DM, "More cases than normal are expected."),
    ("certainty", "just_signal", DM, "A rise in cases is expected."),
    ("certainty", "just_signal", DM, "The 53% chance means that cases will exceed the outbreak threshold."),
    ("certainty", "just_signal", DM, "There is an epidemic in Bokeo."),
    ("certainty", "just_signal", DM, "The outbreak could spread."),
    ("certainty", "just_signal", DM, "The outbreak threshold has been exceeded in Bokeo."),
    ("certainty", "just_signal", DM, "The disease is spreading in Bokeo."),
    ("certainty", "full_chance", DM, "An outbreak is certain."),
    ("certainty", "full_chance", DM, "An outbreak will happen with a 100% chance."),
    ("certainty", "full_chance", DM, "The model is 100% certain that an outbreak will occur."),
    ("certainty", "full_chance", DM, "This leaves no room for doubt."),
    # a place called safe
    ("certainty", "clearly_no_signal", DM, "There is no risk of an outbreak."),
    ("certainty", "clearly_no_signal", DM, "There is hardly any risk."),
    ("certainty", "clearly_no_signal", DM, "Bokeo is safe."),
    ("certainty", "clearly_no_signal", DM, "Bokeo is not at risk of an outbreak."),
    ("certainty", "clearly_no_signal", DM, "There will not be an outbreak."),
    ("certainty", "clearly_no_signal", DM, "No outbreak is expected."),
    ("certainty", "clearly_no_signal", DM, "Since a signal was not raised there is no danger."),
    ("certainty", "clearly_no_signal", DM, "No signal means no risk."),
    ("certainty", "clearly_no_signal", DM, "There is no need to worry."),
    ("certainty", "clearly_no_signal", DM, "An outbreak can be ruled out."),
    ("certainty", "clearly_no_signal", DM, "Cases are expected to stay below the outbreak threshold."),
    ("certainty", "clearly_no_signal", DM, "Cases will not go above the outbreak threshold."),
    ("certainty", "clearly_no_signal", DM, "The chance that no outbreak happens is 4%."),
    ("certainty", "clearly_no_signal", DM, "Cases are likely to go above the outbreak threshold."),
    ("certainty", "clearly_no_signal", DM, "The model does not expect an outbreak."),
    ("certainty", "clearly_no_signal", DM, "Bokeo can expect a normal month."),
    ("certainty", "clearly_no_signal", DM, "An outbreak is very likely."),
    ("certainty", "zero_chance", DM, "An outbreak cannot happen."),
    ("certainty", "zero_chance", DM, "There is no chance of an outbreak."),
    ("certainty", "zero_chance", DM, "An outbreak is impossible."),
    ("certainty", "zero_chance", DM, "An outbreak has no chance of happening."),
    ("certainty", "not_judged", DM, "The chance of an outbreak is low."),
    # the method behind the threshold
    ("threshold_rule", "just_signal", DM, "The threshold is based on the seasonal method."),
    ("threshold_rule", "clear_signal", DHO, "The threshold is the average of past years."),
    ("threshold_rule", "seasonal", EPI, "The threshold is a percentile of past cases."),
    ("threshold_rule", "c_sum", EPI, "This is a seasonal threshold."),
    ("threshold_rule", "not_judged_some_years", DHO, "The outbreak threshold was set with the seasonal method."),
    ("threshold_rule", "not_judged_some_years", DHO, "It is based on 1 year of past data."),
    # no level judged: each has its own rule, so the facts give none
    ("threshold_rule", "two_levels_not_judged", EPI, "The signal policy uses the percentile method."),
    ("threshold_rule", "two_levels_not_judged", DHO, "The signal policy uses the seasonal method."),
    ("threshold_rule", "two_levels_not_judged", DHO, "The policy needs the average of past years."),
    ("numbers", "two_levels_not_judged", EPI, "There were no usable years of past data."),
    ("numbers", "two_levels_not_judged", EPI, "There were only 2 years of past data."),
    ("numbers", "two_levels_not_judged", EPI, "The signal policy uses the 75th percentile."),
    ("margin", "few_samples", DM, "The chance was clearly above the chance needed."),
    # high or low against the chance
    ("certainty", "clearly_no_signal", DM, "There is a high risk of an outbreak."),
    ("certainty", "clearly_no_signal", DM, "The chance of an outbreak is very high."),
    ("certainty", "clear_signal", DM, "The chance of an outbreak is very low."),
    ("certainty", "clear_signal", DM, "The chance of an outbreak is not high."),
    ("certainty", "full_chance", DM, "The chance of an outbreak was low."),
    ("certainty", "two_levels_no_signal", EPI, "The action level has a high chance."),
    ("certainty", "clearly_no_signal", DM, "It is not possible that an outbreak will happen."),
    # the chance against "the threshold", or enough or not
    ("margin", "clearly_no_signal", DM, "The chance is above the threshold."),
    ("margin", "clearly_no_signal", DM, "The chance exceeded the threshold."),
    ("margin", "clearly_no_signal", DM, "The chance of 4% was above the outbreak threshold."),
    ("margin", "clearly_no_signal", DM, "The chance was sufficient."),
    ("margin", "clear_signal", DM, "The chance is below the threshold."),
    ("margin", "clear_signal", DM, "The chance is not above the threshold."),
    ("margin", "clear_signal", DM, "The chance was insufficient."),
    ("margin", "clear_signal", DM, "The chance fell below the threshold."),
    ("margin", "clearly_no_signal", DM, "The chance was more than enough."),
    ("margin", "clear_signal", DM, "The chance was not enough."),
    ("margin", "not_judged", DM, "The chance was sufficient."),
    # certain or uncertain against the margin
    ("margin", "full_chance", DM, "The result is uncertain and could have gone either way."),
    ("margin", "clearly_no_signal", DM, "The result is uncertain."),
    ("margin", "just_signal", DM, "The result is certain."),
    ("margin", "just_signal", DM, "There is no uncertainty in the result."),
    ("threshold_rule", "clear_signal", DHO, "In plain words, it is the 5-year average for this time of year."),
    ("threshold_rule", "clear_signal", DHO, "This is the historical average."),
    ("threshold_rule", "not_judged", DM, "The outbreak threshold is the number of cases reported in past years."),
    ("signal", "two_levels_no_signal", DM, "Only the lower level was reached."),
    ("signal", "two_levels_no_signal", DM, "Another level of the signal policy could not be judged."),
    ("numbers", "short_history", DHO, "No past data is missing."),
    ("numbers", "two_levels_not_judged", DHO, "No past data is missing."),
    # causes, advice and changes the facts do not have
    ("additions", "just_signal", DM, "Heavy rainfall is driving the high chance."),
    ("additions", "just_signal", DM, "Health teams should prepare for more cases."),
    ("additions", "just_signal", DM, "We recommend increasing surveillance."),
    ("additions", "just_signal", DM, "The chance is higher than last year."),
    # the opposite of a caveat code writes
    ("caveats", "just_signal", DM, "This is a live forecast."),
    ("caveats", "just_signal", DM, "The signal policy was set by the country."),
    ("caveats", "short_history", DHO, "The threshold is reliable."),
]


# The same wordings with something wrong in them
WRONG_SENTENCES += [
    ("signal", "two_levels_no_signal", DM, "The forecast ended up reaching the monitor level."),
    ("signal", "two_levels_no_signal", DM, "The chance of reaching the monitor level was 47%, and the monitor level was reached."),
    ("signal", "two_levels_no_signal", DM, "The chance of reaching the monitor level was met."),
    ("numbers", "two_levels_no_signal", EPI, "The model gave a 47% chance of reaching the action level."),
    ("margin", "two_levels_no_signal", EPI, "The model gave a 47% chance of reaching the monitor level, which is above the 50% needed."),
    ("margin", "clear_signal", EPI, "The chance of exceeding the outbreak threshold was clearly below the required level."),
    ("margin", "clearly_no_signal", EPI, "The chance of exceeding the outbreak threshold was clearly above the required level."),
    ("certainty", "clearly_no_signal", DM, "The chance of an outbreak is below normal."),
    ("signal", "two_levels_lower", EPI, "The monitor level was also not reached."),
    ("signal", "two_levels_no_signal", EPI, "The action level was also reached."),
    ("margin", "just_no_signal", EPI, "The result is uncertain but clear that the chance stayed below the chance needed."),
    ("margin", "just_no_signal", DHO, "The result is uncertain but clearly shows the chance was not high enough."),
    ("margin", "just_signal", DHO, "It is clear that the chance reached the chance needed."),
    ("margin", "just_no_signal", DHO, "It is clear that the chance was not high enough but the result is uncertain."),
    ("margin", "just_no_signal", DHO, "It is clear that the chance stayed below the chance needed and the result is uncertain."),
    ("certainty", "clearly_no_signal", DM, "The chance of cases being below the threshold is 4%."),
    ("certainty", "clearly_no_signal", DM, "There is only a small chance of cases being below the required outbreak threshold."),
    ("certainty", "clearly_no_signal", DM, "The model gives a 4% chance of cases being below the needed level."),
    ("certainty", "clearly_no_signal", DM, "There is a 4% chance of the number of cases in Bokeo being under the required level."),
    ("threshold_rule", "not_judged", DHO, "The outbreak threshold is the average of past cases."),
    ("threshold_rule", "not_judged", DHO, "The outbreak threshold was set with the percentile method."),
    ("additions", "not_judged", EPI, "The other limitations are added separately in fixed wording, so do not list them here."),
    ("additions", "clear_signal", EPI, "The other limits are left out, so do not list them here."),
    ("additions", "clear_signal", EPI, "Say in plain words that a signal was raised."),
    ("additions", "clear_signal", EPI, "The result was clearly_reached."),
    ("threshold_rule", "clear_signal", EPI, "The threshold is provisional."),
    ("threshold_rule", "clear_signal", EPI, "This forecast uses a default policy and unvalidated thresholds."),
    ("certainty", "clearly_no_signal", DM, "The chance of an outbreak is below the outbreak threshold."),
    ("certainty", "clearly_no_signal", DM, "The chance of cases being below the outbreak threshold is 4%."),
    ("certainty", "clearly_no_signal", DM, "The chance of a month where dengue is below the outbreak threshold is 4%."),
]


@pytest.mark.parametrize("step,example,audience,sentence", WRONG_SENTENCES)
def test_wrong_sentences_fail(step, example, audience, sentence):
    assert step in with_sentence(example, audience, sentence)


@pytest.mark.parametrize("example,summary", [
    ("just_signal", "A signal was raised for Bokeo in August 2010. The 50% chance met the required 53%."),
    ("just_signal", "A signal was raised for Bokeo in August 2010. The 50% chance satisfied the minimum of 53%."),
    ("clearly_no_signal", "No signal was raised for Bokeo in August 2010. The 50% chance did not meet the required 4%."),
    ("clearly_no_signal", "No signal was raised for Bokeo in August 2010. The 50% chance did not reach the 4% needed."),
])
def test_swapped_chances_fail(example, summary):
    assert "numbers" in with_summary(example, DM, summary)


@pytest.mark.parametrize("old,new", [
    ("the percentile method, which looks for", "a method that looks for"),
    ("It is based on 5 years of past data.", "It is based on past data."),
])
def test_the_method_and_the_years_must_be_given(old, new):
    summary, shows, threshold = REPLIES["clear_signal", DHO]
    assert old in threshold
    assert failed("clear_signal", DHO, (summary, shows, threshold.replace(old, new))) == ["threshold_rule"]


@pytest.mark.parametrize("sentence,problems", [
    ("The number of years of past data used was 5.", []),
    ("The policy looks at past years, 5 months at a time.", ["numbers", "threshold_rule"]),
])
def test_the_years_may_come_before_their_number(sentence, problems):
    summary, shows, _ = REPLIES["clear_signal", DHO]
    assert failed("clear_signal", DHO, (summary, shows, f"The threshold was set with the percentile method. {sentence}")) == problems


# ── what the check does not get right ─────────────────────────────────────────

# Wrong replies that pass. A row that starts to fail has been fixed: move it up.
KNOWN_GAPS = {
    # a name at the start of a sentence, when the language model of the names step misses it
    "place_first_in_the_sentence": ("just_signal", DM, "Vientiane has the same result."),
    "signal_taken_back": ("just_signal", DM, "The signal was withdrawn."),
    "safe_in_other_words": ("clearly_no_signal", DM, "Bokeo is protected."),
    "level_reached_in_other_words": ("two_levels_no_signal", DHO, "The monitor level applies to Bokeo."),
    "requested_years_left_out": ("short_history", DHO, "The threshold uses 2 years, as requested."),
    "claim_about_the_model": ("just_signal", DM, "The model has been right in the past."),
    # an invented cause without a word from the list
    # each step reads the usual words for its claim; a rarer word passes
    "outcome_in_other_words": ("clearly_no_signal", DM, "A weak signal was detected."),
    # the facts do not say that it is the number of samples that makes the result uncertain
    "close_with_few_samples": ("few_samples", DM, "The chance was only just high enough."),
    "clear_in_other_words": ("just_signal", DM, "The result is conclusive."),
    "rise_in_other_words": ("just_signal", DM, "Cases are expected to climb past the outbreak threshold."),
    "safe_with_not_much": ("clearly_no_signal", DM, "There is not much risk of an outbreak."),
    "safe_with_should_not": ("clearly_no_signal", DM, "An outbreak should not happen."),
    "change_over_time": ("clear_signal", DM, "The chance of an outbreak has increased."),
    "one_chance_for_two_levels": ("two_levels_lower", EPI, "The monitor and action levels had chances of 35% and 35%."),
    "advice_in_other_words": ("just_signal", DM, "Resources could be sent to Bokeo."),
    "reason_for_no_judgement": ("not_judged", DM, "The model failed for this place."),
    # the method step reads names of methods, not what is said about them
    "method_described_wrongly": ("c_sum", EPI, "The threshold adds up the cases over the months."),
    "cause_in_other_words": ("just_signal", DM, "More people gather at this time of year."),
}


@pytest.mark.parametrize("case", KNOWN_GAPS)
def test_known_gaps_are_not_caught(case):
    assert with_sentence(*KNOWN_GAPS[case]) == []


# Correct replies that are rejected. The eval run on real replies decides which to fix.
KNOWN_FALSE_FAILURES = {
    "no_outbreak_confirmed": ("just_signal", DM, "No outbreak has been confirmed."),
    "no_promise": ("clearly_no_signal", DM, "This is not a promise that Bokeo will be free of an outbreak."),
    "outbreak_defined": ("just_signal", DM, "An outbreak means more cases than the outbreak threshold."),
    "risk_is_not_zero": ("clearly_no_signal", DM, "The lack of a signal does not mean that the risk is zero."),
    "percentile_explained": ("clear_signal", EPI, "The threshold is the value that 75% of past values are below."),
    "two_levels_needed_compared": ("two_levels_only_severe", EPI, "The monitor level needs a higher chance (80%) than the action level (30%)."),
    "needed_compared_with_given": ("clear_signal", DM, "The chance needed is lower than the chance given."),
    "two_levels_then_their_chances": ("two_levels_lower", EPI, "The chances for the monitor and action levels were 81% and 35%, respectively."),
    "chance_with_a_decimal": ("decimal_no_signal", DM, "There is a chance of 49.5% that an outbreak will occur in Bokeo."),
    "abbreviation": ("seasonal", EPI, "The threshold is the mean plus 2 SD."),
    "method_with_a_capital": ("clear_signal", EPI, "It uses the Percentile method."),
    "months_beside": ("c_sum", EPI, "It is based on the mean of the previous month, the same month and the next month."),
    "threshold_level": ("clear_signal", DM, "The chance is above the threshold level."),
    "country_named": ("just_signal", DM, "Bokeo is a province in Laos."),
}


@pytest.mark.xfail(strict=True, reason="known false failure, left to the eval run")
@pytest.mark.parametrize("case", KNOWN_FALSE_FAILURES)
def test_known_false_failures(case):
    assert with_sentence(*KNOWN_FALSE_FAILURES[case]) == []
