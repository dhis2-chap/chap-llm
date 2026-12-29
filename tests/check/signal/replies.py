"""Correct signal replies, worded the way a 14B model words them, at least one per sample case.

Each is (summary, section bodies). The tests check that they pass, and damage them.
"""

from __future__ import annotations

import json

from chap_llm.contracts.audience import section_headings

EPI, DHO, DM = "epidemiologist", "district_health_officer", "decision_maker"

REPLIES: dict[tuple[str, str], tuple[str, ...]] = {
    ("clear_signal", EPI): (
        "The model raised a signal for Bokeo in August 2010. The chance was clearly above the chance needed.",
        "The forecast, made 2 months ahead, gives a 72% chance that cases exceed the outbreak threshold, compared with the 50% required by the signal policy. The signal was therefore raised by a comfortable margin.",
        "The outbreak threshold is the 75th percentile of the cases reported in the same calendar month in past years, computed from 5 years of past data.",
        "A signal is a warning and not a confirmed outbreak. It reflects the model's forecast only.",
    ),
    ("clear_signal", DHO): (
        "A signal was raised for Bokeo for August 2010, and the chance was well above what was needed.",
        "The model gives a 72% chance that the number of cases will go above the outbreak threshold. At least 50% is needed for a signal, so this was clearly reached. A signal is a warning, not proof that an outbreak is happening.",
        "The threshold was set with the percentile method, which looks for a high value among the cases reported at the same time of year in the past. It is based on 5 years of past data.",
    ),
    ("clear_signal", DM): (
        "The model has raised a signal for Bokeo for August 2010. It gives a 72% chance of an outbreak, clearly above the 50% needed, but this is a warning and not a confirmed outbreak.",
    ),
    ("just_signal", EPI): (
        "A signal was raised for Bokeo in 2010-08, but only just: the chance was 53% against the 50% needed.",
        "The model estimates a 53% probability that reported cases will exceed the outbreak threshold. The signal policy requires a chance of at least 50%, so the requirement was narrowly met.",
        "The threshold corresponds to the 75th percentile of cases in the same month over 5 past years. The policy requested 5 years, and all 5 were available.",
        "The signal does not confirm an outbreak; it is a warning that one is possible.",
    ),
    ("just_signal", DHO): (
        "The forecast raised a signal for Bokeo in August 2010, but the result was close.",
        "The chance needed for a signal is 50%, and the model gave 53%. This means the signal was only just raised. It does not mean that an outbreak is certain or already under way.",
        "The outbreak threshold was calculated using the percentile method. In plain words, it is a high value compared with what was reported in August in earlier years. Five years of past data were used.",
    ),
    ("just_signal", DM): (
        "A signal was raised for Bokeo in August 2010. The chance of an outbreak was 53%, just above the 50% needed, so it was a close call and should be read as a warning rather than a confirmed outbreak.",
    ),
    ("few_samples", EPI): (
        "A signal was raised for Bokeo in August 2010, but the result is uncertain.",
        "The model gives an 80% chance that cases go above the outbreak threshold, and 50% was needed. The chance was high enough, but the result is uncertain.",
        "The threshold was set with the percentile method at the 75th percentile, based on 5 years of past data.",
        "A signal is a warning, not a confirmed outbreak.",
    ),
    ("few_samples", DM): (
        "A signal was raised for Bokeo in August 2010. The model gives an 80% chance and 50% was needed, but the result is uncertain, and a signal is a warning, not a confirmed outbreak.",
    ),
    ("at_the_limit", DM): (
        "The model raised a signal for Bokeo for August 2010, but only just. The chance of 50% exactly met the 50% needed, and a signal is a warning, not a confirmed outbreak.",
    ),
    ("just_no_signal", EPI): (
        "No signal was raised for Bokeo in August 2010, although the chance came close to the chance needed.",
        "The forecast gave a 47% chance of exceeding the outbreak threshold, just short of the 50% needed to raise a signal.",
        "The threshold was set at the 75th percentile of past values for the same month, based on 5 years of past data.",
        "The absence of a signal does not mean that Bokeo is safe. An outbreak can still occur.",
    ),
    ("just_no_signal", DHO): (
        "The model did not raise a signal for Bokeo for August 2010, but it was close.",
        "The model gives a 47% chance that cases go above the outbreak threshold. This is just below the 50% needed for a signal. An outbreak could still happen even though no signal was raised.",
        "The threshold was set by the percentile method, using 5 years of past data for the same time of year.",
    ),
    ("just_no_signal", DM): (
        "There was no signal for Bokeo in August 2010. The model gave a chance of 47%, slightly less than the 50% needed, and an outbreak cannot be ruled out.",
    ),
    ("decimal_no_signal", DM): (
        "No signal was raised for Bokeo in August 2010. The chance was 49.5%, just under the 50% that is needed, so an outbreak can still happen.",
    ),
    ("clearly_no_signal", EPI): (
        "The forecast for Bokeo in August 2010 did not raise a signal.",
        "The model's chance of an outbreak was 4%, well below the 50% required under the signal policy.",
        "The outbreak threshold is defined by the percentile strategy (75th percentile) with 5 years of past data.",
        "This does not guarantee that no outbreak will occur in Bokeo; it only shows that the forecast gave it a low chance.",
    ),
    ("clearly_no_signal", DHO): (
        "No signal was raised for Bokeo in August 2010. The chance was far below the level needed.",
        "The model puts the chance of an outbreak at 4%, while a signal needs at least 50%. No signal does not mean there is no risk: an outbreak can still happen.",
        "The threshold comes from the percentile method and 5 years of past data.",
    ),
    ("clearly_no_signal", DM): (
        "For Bokeo in August 2010, the model raised no signal. The chance of an outbreak was only 4%, clearly below the required 50%, but this does not mean that the area is safe.",
    ),
    ("not_judged", EPI): (
        "It could not be judged whether there is a signal for Bokeo in August 2010.",
        "No outbreak threshold could be computed for this place and month, so no chance could be calculated and nothing was judged. This is not the same as no signal.",
        "The policy uses the percentile method (75th percentile) and requests 5 years of past data, but there were no usable years for Bokeo.",
        "This says nothing about the risk of an outbreak, in either direction.",
    ),
    ("not_judged", DHO): (
        "The model could not determine whether a signal should be raised for Bokeo in August 2010.",
        "An outbreak threshold could not be computed, so the forecast could not be judged. This does not mean that the risk is low or high.",
        "The percentile method needs cases from past years at the same time of year, and there were no usable years of past data.",
    ),
    ("not_judged", DM): (
        "For Bokeo in August 2010 it was not possible to judge whether there is a signal. This tells us nothing about the risk of an outbreak.",
    ),
    ("not_judged_some_years", EPI): (
        "It could not be judged whether there is a signal for Bokeo in August 2010.",
        "No outbreak threshold could be computed for this place and month, so nothing was judged.",
        "The signal policy uses the seasonal method, which adds 2 standard deviations to the mean. There was only 1 year of past data, which is not enough to compute a threshold.",
        "This says nothing about the risk of an outbreak.",
    ),
    ("not_judged_some_years", DHO): (
        "It could not be judged whether there is a signal for Bokeo in August 2010.",
        "No outbreak threshold could be computed, so the forecast could not be judged. This says nothing about the risk of an outbreak.",
        "The signal policy uses the seasonal method, which needs the average number of cases at the same time of year. 1 year of past data is not enough to compute a threshold.",
    ),
    ("two_levels_not_judged", EPI): (
        "It could not be judged whether there is a signal for Bokeo in August 2010.",
        "No outbreak threshold could be computed, so none of the levels could be judged.",
        "No outbreak threshold could be computed for this place and period, because there is not enough past data.",
        "This says nothing about the risk of an outbreak.",
    ),
    ("two_levels_not_judged", DHO): (
        "It could not be judged whether there is a signal for Bokeo in August 2010.",
        "No outbreak threshold could be computed, so nothing was judged. This says nothing about the risk of an outbreak.",
        "An outbreak threshold could not be computed for Bokeo in August 2010.",
    ),
    ("short_history", EPI): (
        "The model raised a clear signal for Bokeo in August 2010.",
        "The chance of cases above the outbreak threshold is 72%, which exceeds the 50% needed by a wide margin.",
        "The threshold is the 75th percentile of past cases. Only 2 years of past data were available instead of the 5 requested, which makes the threshold less reliable.",
        "A signal does not prove that there is an outbreak.",
    ),
    ("short_history", DHO): (
        "A signal was raised for Bokeo in August 2010, with a chance clearly above the one needed.",
        "The chance was 72% and the chance needed was 50%. Remember that a signal is a warning, not a confirmed outbreak.",
        "The threshold was set with the percentile method. The signal policy asks for 5 years of past data, but only two years were used.",
    ),
    ("full_chance", EPI): (
        "A signal was raised for Bokeo in August 2010, clearly above the chance needed.",
        "The model gives a 100% chance of exceeding the outbreak threshold, against 50% needed: all of the model's forecast samples are above the threshold.",
        "The threshold is the 75th percentile, based on 2 of the 5 years requested.",
        "A chance of 100% does not make an outbreak certain. A signal is a warning, not a confirmed outbreak.",
    ),
    ("full_chance", DHO): (
        "The model raised a signal for Bokeo in August 2010, and it was not close.",
        "The model gives a 100% chance that cases go above the outbreak threshold, and 50% was needed. This is the model's own estimate and does not mean that an outbreak will definitely happen.",
        "The percentile method was used with 2 years of past data, although 5 years were requested.",
    ),
    ("full_chance", DM): (
        "A signal was raised for Bokeo in August 2010. The model gives a 100% chance of an outbreak, far above the 50% needed, but a signal is still only a warning and not a confirmed outbreak.",
    ),
    ("zero_chance", EPI): (
        "No signal was raised for Bokeo in August 2010.",
        "The chance given by the model is 0%, far below the 50% needed. None of the forecast samples are above the outbreak threshold.",
        "The 75th percentile of 5 years of past data was used as the threshold.",
        "A chance of 0% from the model does not mean that an outbreak is impossible.",
    ),
    ("zero_chance", DHO): (
        "The model did not raise a signal for Bokeo in August 2010, and the result was not close.",
        "The model gives a 0% chance that cases will be above the outbreak threshold, compared to the 50% needed. That is what the model expects, and an outbreak can still happen.",
        "The percentile method was applied to five years of past data.",
    ),
    ("zero_chance", DM): (
        "The model raised no signal for Bokeo in August 2010. It gives a 0% chance of an outbreak, clearly below the 50% needed, but that does not mean an outbreak cannot happen.",
    ),
    ("zero_threshold", DHO): (
        "A signal was raised for Bokeo in August 2010.",
        "The chance is 72%, well above the 50% needed. This is a warning, not a confirmed outbreak.",
        "The percentile method was used, based on 5 years of past data.",
    ),
    ("seasonal", EPI): (
        "A signal was raised for Bokeo in August 2010.",
        "With a forecast chance of 72% versus 50% needed, the level was clearly exceeded.",
        "The seasonal method sets the threshold at the mean of the same month in past years plus 2 standard deviations. It uses all available years, here 8 years of past data.",
        "The signal is not a confirmed outbreak.",
    ),
    ("c_sum", EPI): (
        "The forecast did not trigger a signal for Bokeo in August 2010.",
        "The chance was 4%, clearly below the 50% needed.",
        "The C-SUM method takes the mean over the month and its neighbours in 5 past years and adds 1.96 standard deviations.",
        "An outbreak may still occur without a signal.",
    ),
    ("c_sum_january", EPI): (
        "No signal was raised for Bokeo in January 2010.",
        "The chance was 4%, clearly below the 50% needed.",
        "The threshold was set with the C-SUM method: the average number of cases in the same month and the months just before and after it, plus 1.96 standard deviations. It is based on 4 years of past data.",
        "An outbreak can still happen without a signal.",
    ),
    ("c_sum_january", DHO): (
        "No signal was raised for Bokeo in January 2010, and the result was clear.",
        "The model gives a 4% chance that cases go above the outbreak threshold, clearly below the 50% needed. An outbreak can still happen.",
        "The threshold was set with the C-SUM method, from the average number of cases around the same time of year. It is based on 4 years of past data.",
    ),
    ("weekly", EPI): (
        "A signal was raised for Bokeo for week 3 of 2024.",
        "Two weeks ahead, the model gives a 72% chance against a 50% chance needed.",
        "The threshold is the 75th percentile of the same week in the 5 most recent years.",
        "It is a warning, not a confirmed outbreak.",
    ),
    ("weekly", DHO): (
        "The model raised a signal for Bokeo for 2024-W03.",
        "The chance is 72%, which is higher than the 50% needed. It is a warning and not a confirmed outbreak.",
        "The percentile method uses 5 years of past data.",
    ),
    ("two_levels_lower", EPI): (
        "A signal was raised for Bokeo in August 2010 at the monitor level.",
        "The monitor level was clearly reached, with a chance of 81% against 50% needed. The action level was not reached: its chance was 35%, clearly below the 50% needed.",
        "The threshold for this level is the 75th percentile of 5 years of past data.",
        "A signal at the monitor level is a warning, not a confirmed outbreak.",
    ),
    ("two_levels_lower", DHO): (
        "A monitor signal was raised for Bokeo in August 2010.",
        "The signal is at the monitor level. The chance was 81% and 50% was needed, so it was well above. This is a warning, not a confirmed outbreak.",
        "The percentile method was used with 5 years of past data.",
    ),
    ("two_levels_lower", DM): (
        "The model raised a signal at the monitor level for Bokeo in August 2010. The chance was 81%, clearly more than the 50% needed, but it is only a warning and not a confirmed outbreak.",
    ),
    ("two_levels_just", EPI): (
        "The model raised a signal at the monitor level for Bokeo in August 2010, but only just.",
        "For the monitor level, the chance was 53%, just above the 50% needed. For the action level, the chance was 18%, far below the 50% needed, so this level was not reached.",
        "The threshold is the 75th percentile, using 5 years of past data.",
        "The signal is a warning and does not confirm that an outbreak is occurring.",
    ),
    ("two_levels_only_severe", EPI): (
        "A signal was raised for Bokeo in August 2010 at the action level.",
        "The action level was reached with a 40% chance against the 30% needed. The monitor level was not reached, because its chance of 60% was clearly below the 80% needed.",
        "For the action level the threshold is the 95th percentile, from 5 years of past data.",
        "This is a warning, not a confirmed outbreak.",
    ),
    ("two_levels_only_severe", DM): (
        "The model raised a signal at the action level for Bokeo in August 2010. The chance was 40%, clearly above the 30% needed; it is a warning, not a confirmed outbreak.",
    ),
    ("two_levels_no_signal", EPI): (
        "No signal was raised for Bokeo in August 2010: neither level was reached.",
        "The monitor level came closest, with a chance of 47%, just below the 50% needed. The action level had a chance of 12%, clearly below the 50% needed.",
        "The monitor threshold is the 75th percentile, computed from 5 years of past data.",
        "An outbreak can still happen without a signal.",
    ),
    ("two_levels_no_signal", DHO): (
        "No signal was raised for Bokeo in August 2010, but the monitor level was nearly reached.",
        "At the monitor level the chance was 47%, just below the 50% needed, so this level was not reached. An outbreak can still happen without a signal.",
        "The threshold was set with the percentile method, based on 5 years of past data.",
    ),
    ("two_levels_no_signal", DM): (
        "The model raised no signal for Bokeo in August 2010, not even at the monitor level. The chance for that level was 47%, just below the 50% needed, and an outbreak can still happen.",
    ),
    ("two_levels_one_not_judged", EPI): (
        "No signal was raised for Bokeo in August 2010.",
        "The monitor level was not reached: the chance was 47%, just below the 50% needed. The action level could not be judged, because no threshold could be computed for it.",
        "The threshold is the 75th percentile of 5 years of past data.",
        "An outbreak can still happen without a signal.",
    ),
}


def as_json(audience: str, summary: str, *bodies: str) -> str:
    """The reply as the LLM sends it."""
    headings = section_headings(audience, "signal")
    return json.dumps({"summary": summary, "sections": [
        {"heading": heading, "body": body} for heading, body in zip(headings, bodies, strict=True)]}, ensure_ascii=False)
