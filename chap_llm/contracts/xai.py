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

from typing import Literal, Optional

from pydantic import BaseModel, Field, model_validator


class FeatureWeight(BaseModel):
    feature: str                     # chap-core's name: "rainfall", "disease_cases_lag_0", "population"
    coefficient: float               # surrogate weight; sign = direction, size on a log scale


class LimeRun(BaseModel):
    seed: int
    weights: list[FeatureWeight] = Field(min_length=1)   # sorted by |coefficient|, largest first
    surrogate_r2: float              # weighted R² of the surrogate around this forecast
    effective_n: float               # effective number of perturbations after weighting
    delta_eloss: Optional[float] = None   # faithfulness check; None when not computed
    auc_top_k: Optional[float] = None
    auc_bottom_k: Optional[float] = None


class SegmentSpan(BaseModel):
    """The time periods one history segment covers, e.g. lag 0 = "2024-09" to "2025-12"."""

    lag: int = Field(ge=0)           # 0 = the most recent segment
    first_period: str                # chap time period, e.g. "2024-09"
    last_period: str


class LimeSettings(BaseModel):
    granularity: int
    num_perturbations: int
    surrogate: str
    segmenter: str
    sampler: str
    weighter: str


class LimeResult(BaseModel):
    schema_version: Literal["0.1"] = "0.1"

    # what is explained
    model_name: str
    model_version: Optional[str] = None       # None if unknown
    training_data: Optional[str] = None       # what the model was trained on; None if unknown
    location: str
    horizon: int = Field(ge=1)

    # how, and the results
    settings: LimeSettings
    runs: list[LimeRun] = Field(min_length=1)

    # the inputs the model declares it uses; None when the model does not declare them
    features_used_by_model: Optional[list[str]] = None

    # the time periods each history segment (``<input>_lag_<k>``) covers. chap-core cuts
    # every input's history into the same segments, so one list serves all inputs.
    # None when unknown; then the facts cannot say how recent "recent" is.
    segment_periods: Optional[list[SegmentSpan]] = None

    @model_validator(mode="after")
    def _runs_are_comparable(self) -> LimeResult:
        seeds = [run.seed for run in self.runs]
        if len(set(seeds)) != len(seeds):
            raise ValueError(f"Each run needs its own seed, got {seeds}.")
        features = {frozenset(w.feature for w in run.weights) for run in self.runs}
        if len(features) != 1:
            raise ValueError("Every run must have weights for the same features.")
        if self.segment_periods is not None:
            lags = sorted(span.lag for span in self.segment_periods)
            if lags != list(range(len(lags))):
                raise ValueError(f"segment_periods must cover lags 0..n-1 once each, got {lags}.")
        return self
