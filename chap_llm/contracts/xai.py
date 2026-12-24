"""The XAI contract: LIME results for one forecast, as chap-core's explain() returns them.

One LimeResult explains one forecast: one trained model, one location, one horizon.
It holds one LimeRun per seed. LIME draws random perturbations, so a single run is one
random draw; several seeds show which features are stable (FINDINGS §22).

The contract holds the numbers only, with no judgements: which features are main
drivers, and which are not reliable, is decided in the facts layer.

Units: a coefficient is the weight of the ridge surrogate, which chap-core fits to
log1p of the forecast. So its sign is the direction (+ pushes the forecast up), but its
size is on a log scale, not in cases. A feature named ``<input>_lag_<k>`` is time
segment k of that input's history, with ``lag_0`` the most recent segment.
"""

from __future__ import annotations

from typing import Annotated, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# text that must not be empty: a missing value is None, never "" (CLAUDE.md)
Text = Annotated[str, Field(min_length=1)]


class FeatureWeight(BaseModel):
    """One feature's weight. ``input``, ``lag`` and ``future_step`` say which input and which
    part of it the feature is. The adapter fills them with chap-core's own name parser
    (``explainability.plot.parse_coefficients``); chap-llm does not parse names itself."""

    model_config = ConfigDict(allow_inf_nan=False, revalidate_instances="always")

    feature: Text                    # chap-core's name: "rainfall", "disease_cases_lag_0", "rainfall_fut_2"
    input: Text                      # the data column: "rainfall", "disease_cases"
    lag: Optional[int] = Field(default=None, ge=0)          # history segment; None if not segmented
    future_step: Optional[int] = Field(default=None, ge=1)  # forecast period of a future input; None if not split
    coefficient: float               # surrogate weight; sign = direction, size on a log scale

    @model_validator(mode="after")
    def _name_matches_its_parts(self) -> FeatureWeight:
        if self.lag is not None and self.future_step is not None:
            raise ValueError(f"{self.feature}: a feature is a history segment or a future period, not both.")
        if self.lag is not None:
            expected = f"{self.input}_lag_{self.lag}"
        elif self.future_step is not None:
            expected = f"{self.input}_fut_{self.future_step}"
        else:
            expected = self.input
        if self.feature != expected:
            raise ValueError(f"Feature {self.feature!r} does not match its parts (expected {expected!r}).")
        return self


class LimeRun(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, revalidate_instances="always")

    seed: int
    weights: list[FeatureWeight] = Field(min_length=1)   # sorted by |coefficient|, largest first
    surrogate_r2: float = Field(le=1)   # weighted R² of the surrogate around this forecast; may be negative
    effective_n: float = Field(gt=0)    # effective number of perturbations after weighting
    delta_eloss: Optional[float] = None   # faithfulness check; None when not computed
    auc_top_k: Optional[float] = None
    auc_bottom_k: Optional[float] = None

    @field_validator("weights")
    @classmethod
    def _one_weight_per_feature_sorted(cls, weights: list[FeatureWeight]) -> list[FeatureWeight]:
        names = [w.feature for w in weights]
        repeated = sorted({name for name in names if names.count(name) > 1})
        if repeated:
            raise ValueError(f"Each feature may appear once per run, repeated: {repeated}.")
        return sorted(weights, key=lambda w: abs(w.coefficient), reverse=True)


def _shape(period: str) -> str:
    """A period's format, with digits as 9: "2024-01" -> "9999-99", "2024-W03" -> "9999-W99",
    "2024-S03" (a Sunday week) -> "9999-S99", "2024-01-05" -> "9999-99-99"."""
    return "".join("9" if ch.isdigit() else ch for ch in period)


class SegmentSpan(BaseModel):
    """The time periods one history segment covers, e.g. lag 0 = "2024-09" to "2025-12"."""

    model_config = ConfigDict(revalidate_instances="always")

    lag: int = Field(ge=0)           # 0 = the most recent segment
    first_period: Text               # chap time period, e.g. "2024-09"; all spans use one format
    last_period: Text

    @model_validator(mode="after")
    def _in_time_order(self) -> SegmentSpan:
        if _shape(self.first_period) != _shape(self.last_period):
            raise ValueError(f"Segment {self.lag} mixes period formats: {self.first_period}, {self.last_period}.")
        # periods of one format compare as text in time order ("2009-04" < "2010-12")
        if self.first_period > self.last_period:
            raise ValueError(f"Segment {self.lag} runs backwards: {self.first_period} to {self.last_period}.")
        return self


class LimeSettings(BaseModel):
    model_config = ConfigDict(revalidate_instances="always")

    granularity: int = Field(ge=1)
    num_perturbations: int = Field(ge=1)
    surrogate: Text
    segmenter: Text
    sampler: Text
    weighter: Text


class LimeResult(BaseModel):
    model_config = ConfigDict(revalidate_instances="always")

    schema_version: Literal["0.1"] = "0.1"

    # what is explained
    model_name: Text
    model_version: Optional[Text] = None      # None if unknown
    training_data: Optional[Text] = None      # what the model was trained on; None if unknown
    location: Text
    horizon: int = Field(ge=1)

    # how, and the results
    settings: LimeSettings
    runs: list[LimeRun] = Field(min_length=1)

    # the inputs the model declares it uses, as data columns (FeatureWeight.input form). None
    # when the model does not declare them. A declared input may have no weight (LIME left it
    # out); the facts layer flags that (declared_inputs_not_explained).
    features_used_by_model: Optional[list[Text]] = Field(default=None, min_length=1)

    # the column the model forecasts ("disease_cases"), from the model template; None if
    # unknown. chap-core's template lists covariates only, so unless features_used_by_model
    # lists it, the facts layer treats the target as "not known" (declared_by_model None).
    # Required with features_used_by_model: without it the case history cannot be told
    # apart from an input the model does not use.
    target: Optional[Text] = None

    # per input, the time periods each history segment (``<input>_lag_<k>``) covers. Some
    # chap-core segmenters cut each input's history differently, so each input has its own
    # list (the adapter fills it from chap-core's per-input segment indices). Each list is
    # stored in lag order, so list position = lag (chap-core lists the oldest first). None
    # when unknown; then the facts cannot say how recent "recent" is.
    segment_periods: Optional[dict[Text, list[SegmentSpan]]] = None

    @model_validator(mode="after")
    def _target_with_declared_inputs(self) -> LimeResult:
        if self.target is not None:
            if not self.target.strip():
                raise ValueError("target is blank; pass None when it is unknown.")
            inputs = {w.input for w in self.runs[0].weights}
            if self.target not in inputs:
                # chap-core's LIME always explains the target's own history, so a target that
                # names no input is a wrong name, and its history would look undeclared
                raise ValueError(f"target {self.target!r} is not an input of the explanation: {sorted(inputs)}.")
        if self.features_used_by_model is not None and self.target is None:
            raise ValueError(
                "features_used_by_model needs target too (the column the model forecasts), so the "
                "model's own case history is not taken for an input the model does not use."
            )
        return self

    @model_validator(mode="after")
    def _runs_are_comparable(self) -> LimeResult:
        seeds = [run.seed for run in self.runs]
        if len(set(seeds)) != len(seeds):
            raise ValueError(f"Each run needs its own seed, got {seeds}.")
        features = {
            frozenset((w.feature, w.input, w.lag, w.future_step) for w in run.weights) for run in self.runs
        }
        if len(features) != 1:
            raise ValueError("Every run must have weights for the same features, with the same parts.")
        weights = self.runs[0].weights
        future = [w for w in weights if w.future_step is not None]
        if future and self.horizon == 1:
            # chap-core splits a future input into _fut_ steps only when it changes over the horizon
            raise ValueError(f"Future-step features need a horizon above 1: {sorted(w.feature for w in future)}.")
        too_far = sorted(w.feature for w in future if w.future_step > self.horizon)
        if too_far:
            raise ValueError(f"Future features beyond horizon {self.horizon}: {too_far}.")
        whole = {w.input for w in weights if w.lag is None and w.future_step is None}
        both = sorted(whole & {w.input for w in future})
        if both:
            raise ValueError(f"An input is either one feature or split into future steps, not both: {both}.")
        too_many = [run.seed for run in self.runs if run.effective_n > self.settings.num_perturbations]
        if too_many:
            raise ValueError(
                f"Effective N above the {self.settings.num_perturbations} perturbations in seeds {too_many}."
            )
        declared = self.features_used_by_model or []
        if len(set(declared)) != len(declared):
            raise ValueError(f"features_used_by_model repeats an input: {declared}.")
        if self.segment_periods is not None:
            self._check_segment_periods(weights)
        return self

    def _check_segment_periods(self, weights: list[FeatureWeight]) -> None:
        lags_by_input: dict[str, list[int]] = {}
        for w in weights:
            if w.lag is not None:
                lags_by_input.setdefault(w.input, []).append(w.lag)
        if set(self.segment_periods) != set(lags_by_input):
            raise ValueError(
                f"segment_periods must have spans for the inputs with lags {sorted(lags_by_input)}, "
                f"got {sorted(self.segment_periods)}."
            )
        shapes = {_shape(span.first_period) for spans in self.segment_periods.values() for span in spans}
        if len(shapes) > 1:
            raise ValueError(f"segment_periods mix period formats: {sorted(shapes)}.")
        for name in self.segment_periods:
            self.segment_periods[name] = sorted(self.segment_periods[name], key=lambda span: span.lag)
            spans = self.segment_periods[name]
            lags = sorted(lags_by_input[name])
            if [span.lag for span in spans] != lags:
                raise ValueError(
                    f"segment_periods[{name!r}] must have one span per lag in the weights {lags}, "
                    f"got {[span.lag for span in spans]}."
                )
            for newer, older in zip(spans, spans[1:]):
                if not older.last_period < newer.first_period:
                    raise ValueError(
                        f"{name}: segment {older.lag} ({older.first_period} to {older.last_period}) must end "
                        f"before segment {newer.lag} ({newer.first_period} to {newer.last_period}) starts; "
                        "lag 0 is the most recent."
                    )
