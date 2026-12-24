"""The caveat sentences of an XAI (LIME) result: written by code, not by the LLM.

The facts layer lists the caveat codes that apply (``facts["caveats"]``).
``chap_llm.facts.caveats.build_caveats`` turns each code into one fixed sentence for
the audience, from the table here.

Tone per audience:
- epidemiologist: technical words are fine (repeated runs, linear summary).
- district_health_officer: plain words about what the forecast relies on.
- decision_maker: short, no method names.

A sentence has no digits and no code words, and every code the facts layer can emit has
a sentence for every audience (the tests enforce both).
"""

from __future__ import annotations

from typing import Any

CAVEAT_TEXTS: dict[str, dict[str, str]] = {
    "single_forecast": {
        "epidemiologist": "This explains one forecast, for one place and one forecast horizon; other forecasts from the same model may rely on other inputs.",
        "district_health_officer": "This explains one forecast for one place only; the model may rely on other inputs for other places or times.",
        "decision_maker": "This explains a single forecast, not the model in general.",
    },
    "not_causal": {
        "epidemiologist": "The explanation shows which inputs the forecast relies on, not what causes outbreaks; an input the model leans on need not drive disease.",
        "district_health_officer": "This shows what the model relies on to make its forecast, not what causes cases to rise or fall.",
        "decision_maker": "It shows what the model relies on, not what causes disease.",
    },
    "thresholds_unvalidated": {
        "epidemiologist": "The cut-offs that decide which inputs count as main drivers and whether the fit is weak are provisional and not yet validated by experts.",
        "district_health_officer": "The rules used to pick the main drivers are provisional and have not been checked by experts yet.",
        "decision_maker": "The rules used here have not been validated by experts yet.",
    },
    "single_run": {
        "epidemiologist": "The explanation method was run only once, so it cannot show whether the weights hold up when the method is repeated, and no main driver is named.",
        "district_health_officer": "The explanation was worked out only once, so it cannot say which inputs mattered most for this forecast.",
        "decision_maker": "The explanation was worked out only once, so it cannot say which inputs mattered most.",
    },
    "too_few_runs": {
        "epidemiologist": "The explanation method was run too few times to test whether the weights hold up when it is repeated, so no main driver is named.",
        "district_health_officer": "The explanation was worked out too few times to say which inputs mattered most for this forecast.",
        "decision_maker": "The explanation was worked out too few times to say which inputs mattered most.",
    },
    "too_few_features": {
        "epidemiologist": "The explanation has too few parts to say which of them carries a clear share of the weight, so no main driver is named.",
        "district_health_officer": "The explanation is too small to pick out which inputs mattered most for this forecast.",
        "decision_maker": "The explanation is too small to say which inputs mattered most.",
    },
    "unreliable_inputs": {
        "epidemiologist": "Inputs, or periods of an input, not named as main drivers carried too small a share of the weight, or their direction did not hold up over the repeated runs, so the explanation cannot say how they affect this forecast.",
        "district_health_officer": "The explanation cannot say how inputs not named as main drivers affect this forecast, because their effect was small or not consistent.",
        "decision_maker": "The explanation cannot say how inputs not named as main drivers affect this forecast.",
    },
    "no_main_driver": {
        "epidemiologist": "The explanation could not show that any input carried a clear share of the weight with a direction that held up over the repeated runs, so no main driver can be named.",
        "district_health_officer": "The explanation could not show that any input had an effect that was both large enough and consistent in direction, so no main driver can be named for this forecast.",
        "decision_maker": "The explanation could not show that any input clearly and consistently drove this forecast.",
    },
    "weak_surrogate_fit": {
        "epidemiologist": "The linear summary fits the model poorly around this forecast, so the explanation is only partial: the model also reacts to combinations of inputs that a straight-line summary cannot show.",
        "district_health_officer": "The explanation only partly captures how the model reached this forecast; the model also reacts to combinations of inputs that are not shown.",
        "decision_maker": "The explanation only partly captures how the model reached this forecast.",
    },
    "declared_inputs_not_explained": {
        "epidemiologist": "The model lists inputs that the explanation gave no weight at all, so it says nothing about how those inputs affect this forecast.",
        "district_health_officer": "One or more inputs the model uses were not covered by the explanation, so it says nothing about them.",
        "decision_maker": "One or more inputs the model uses were not covered by the explanation.",
    },
    "unused_inputs_weighted": {
        "epidemiologist": "One or more main drivers are inputs the model does not declare that it uses; the explanation method can give weight to an input that moves together with one the model does use, so treat those drivers with caution.",
        "district_health_officer": "At least one main driver is not listed among the model's inputs, so treat that part of the explanation with caution.",
        "decision_maker": "Part of the explanation points to inputs not listed among the model's inputs, so treat it with caution.",
    },
}


def caveat_sentences(codes: list[str], audience: str, facts: dict[str, Any]) -> list[tuple[str, str]]:
    """``(code, sentence)`` pairs for these known codes, in the same order, for this audience.

    The XAI sentences need nothing else from the facts. The codes and the audience are
    already validated by ``build_caveats``.
    """
    return [(code, CAVEAT_TEXTS[code][audience]) for code in codes]
