"""The signal contract: one forecast for one place and period, judged against a signal policy.

One SignalResult answers "did this forecast raise a signal here, and by how much?". It also
covers a forecast that raised none. It holds the numbers only, with no judgements: how close
the chance is to the limit, and which caveats apply, is decided in the facts layer.

How Chap decides (chap-core ``signal_service.raise_signals_for_prediction``): for each level
of the policy, the chance is the share of forecast samples above that level's outbreak
threshold. A level is reached when its chance is at least the chance the policy asks for.
The signal carries the last level reached in the policy's order (least to most severe).

Privacy: ``threshold`` is a number of cases, and can equal one past year's reported count
(the 75th percentile of five values is the fourth of them). It is here for a chart and for
tests. The facts layer must never pass it on to the LLM.

The outcome (did an outbreak happen?) is left out on purpose, also for a backtest: the
explanation must not know more than the forecast did.
"""

from __future__ import annotations

from datetime import date
from typing import Annotated, Literal, Optional, Union

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, StringConstraints, model_validator

# text that must not be empty: a missing value is None, never "" (CLAUDE.md)
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


def _calendar(period: str) -> str:
    """"W" or "S" for a week starting on Monday or Sunday, "" for a month."""
    return period[5] if period[5].isalpha() else ""


def _period_number(period: str) -> int:
    """Numbers the periods of one calendar in time order, so the next period is always 1 more.
    Raises ValueError for a week the year does not have. Weeks are ISO weeks, also the ones that
    start on a Sunday: chap-core gives those the number of the ISO week the Sunday is in."""
    year = int(period[:4])
    if not _calendar(period):
        return year * 12 + int(period[5:])
    week = int(period[6:])
    try:
        return date.fromisocalendar(year, week, 1).toordinal() // 7
    except ValueError:
        raise ValueError(f"{year} has no week {week}.") from None


def _exists(period: str) -> str:
    _period_number(period)
    return period


# "2010-12", or "2024-W03" / "2024-S03" for a week starting on Monday / Sunday
Period = Annotated[
    str, StringConstraints(pattern=r"^\d{4}-(0[1-9]|1[0-2]|[WS]\d{2})$"), AfterValidator(_exists)
]
Share = Annotated[float, Field(ge=0, le=1)]

_STRICT = ConfigDict(allow_inf_nan=False, revalidate_instances="always", extra="forbid")


class PercentileRule(BaseModel):
    """The threshold is a percentile of the same month or week in past years."""

    model_config = _STRICT

    strategy: Literal["percentile"] = "percentile"
    quantile: Share
    baseline_years_requested: Optional[int] = Field(default=None, ge=1)  # None: all years there are


class SeasonalRule(BaseModel):
    """The threshold is the mean of the same month or week in all past years, plus a number
    of standard deviations."""

    model_config = _STRICT

    strategy: Literal["seasonal"] = "seasonal"
    std_multiplier: float


class CSumRule(BaseModel):
    """As seasonal, but over the month or week with the one before and after it (WHO C-SUM)."""

    model_config = _STRICT

    strategy: Literal["c_sum"] = "c_sum"
    std_multiplier: float
    baseline_years_requested: Optional[int] = Field(default=None, ge=1)  # None: all years there are


ThresholdRule = Annotated[Union[PercentileRule, SeasonalRule, CSumRule], Field(discriminator="strategy")]


class LevelResult(BaseModel):
    """One level of the signal policy, judged for this forecast."""

    model_config = _STRICT

    name: Text
    rule: ThresholdRule
    # past years the threshold is computed from: within the years the rule looks at, those with
    # a reported value for this place and calendar month or week. For C-SUM, only the years where
    # the period before and after it have one too: chap-core drops the others (always the first
    # year for January and the last for December).
    baseline_years_used: int = Field(ge=0)
    # the most years C-SUM could use here when a number is requested: one fewer than requested for
    # the first and the last period of a year, since the one before or after it is outside. None
    # for the other rules, and when no number is requested or there was no past data.
    baseline_years_possible: Optional[int] = Field(default=None, ge=0)
    threshold: Optional[float] = None  # in cases; None if it could not be computed
    chance: Optional[Share] = None   # share of forecast samples above the threshold; None without one
    chance_needed: Share             # chap-core's alarm_threshold

    @model_validator(mode="after")
    def _chance_needs_a_threshold(self) -> LevelResult:
        if (self.threshold is None) != (self.chance is None):
            raise ValueError(f"Level {self.name!r}: threshold and chance must both be given, or both be None.")
        if self.threshold is not None and self.baseline_years_used == 0:
            raise ValueError(f"Level {self.name!r} has a threshold but no past years to compute it from.")
        requested = getattr(self.rule, "baseline_years_requested", None)
        if requested is not None and self.baseline_years_used > requested:
            raise ValueError(
                f"Level {self.name!r} uses {self.baseline_years_used} past years, more than the {requested} requested."
            )
        possible = self.baseline_years_possible
        if possible is not None and not (requested is not None and self.baseline_years_used <= possible <= requested):
            raise ValueError(
                f"Level {self.name!r}: {possible} possible past years does not fit {self.baseline_years_used} used "
                f"and {requested} requested."
            )
        return self

    @property
    def reached(self) -> Optional[bool]:
        """Whether this level fires, by chap-core's rule. None when it could not be judged."""
        return None if self.chance is None else self.chance >= self.chance_needed


class SignalResult(BaseModel):
    model_config = _STRICT

    schema_version: Literal["0.1"] = "0.1"

    # the forecast
    model_name: Text
    model_version: Optional[Text] = None         # None if unknown
    location: Text
    period: Period                               # the period the forecast is about
    horizon: int = Field(ge=1)                   # periods ahead; 1 = the first one after the data ends
    last_data_period: Optional[Period] = None    # the last period with reported cases before the forecast
    n_samples: int = Field(ge=1)                 # forecast samples behind each chance
    source: Literal["backtest", "live"]

    # the signal policy, levels from least to most severe
    policy_source: Literal["local_default", "chap"]  # chap: the policy the country set up
    policy_name: Optional[Text] = None
    levels: list[LevelResult] = Field(min_length=1)

    @model_validator(mode="after")
    def _levels_and_periods_agree(self) -> SignalResult:
        names = [level.name for level in self.levels]
        if len(set(names)) != len(names):
            raise ValueError(f"Each level needs its own name, got {names}.")
        if self.last_data_period is not None:
            if _calendar(self.last_data_period) != _calendar(self.period):
                raise ValueError(f"Periods from different calendars: {self.last_data_period}, {self.period}.")
            # more than horizon periods apart is fine: the last reports before a forecast can be missing
            if _period_number(self.period) - _period_number(self.last_data_period) < self.horizon:
                raise ValueError(
                    f"The data ({self.last_data_period}) must end before the forecast starts "
                    f"({self.period} is period {self.horizon} of it)."
                )
        return self

    @property
    def level_reached(self) -> Optional[LevelResult]:
        """The level the signal carries: the last one reached. None when there is no signal."""
        reached = [level for level in self.levels if level.reached]
        return reached[-1] if reached else None

    @property
    def raised(self) -> Optional[bool]:
        """Whether there is a signal. None when no level could be judged, which is not "no signal"."""
        if all(level.reached is None for level in self.levels):
            return None
        return self.level_reached is not None
