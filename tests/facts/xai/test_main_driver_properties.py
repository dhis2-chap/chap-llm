"""Properties every main-driver rule must have, checked on many generated results.

The rules R1-R8 were agreed before the rule was chosen (FINDINGS §22). Each test states one
of them; hypothesis generates results with ties, zeros, flipped signs and very different
sizes, and on a failure shrinks to the smallest result that breaks the rule.
"""

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from chap_llm.facts import xai
from chap_llm.facts.xai import build_xai_facts
from tests.factories_xai import make_lime_result, make_run

SIZES = [0.0, 0.001, 0.01, 0.05, 0.1, 0.2, 0.5, 1.0, 1.5, 2.0, 5.0]
NOISE = [0.5, 0.8, 1.0, 1.0, 1.0, 1.2, 2.0]  # 1.0 often, so equal features are common


@st.composite
def coefficient_table(draw, min_features=5, max_features=14, min_seeds=xai.t.MIN_RUNS, max_seeds=5):
    """{feature: [coefficient per seed]}: a size per feature, a noise factor and a sign per seed."""
    n_features = draw(st.integers(min_features, max_features))
    n_seeds = draw(st.integers(min_seeds, max_seeds))
    table = {}
    for i in range(n_features):
        size = draw(st.sampled_from(SIZES))
        flips = draw(st.booleans())  # most features keep one sign; some flip at random
        sign = draw(st.sampled_from([-1.0, 1.0]))
        table[f"x{i}"] = [
            size * draw(st.sampled_from(NOISE)) * (draw(st.sampled_from([-1.0, 1.0])) if flips else sign)
            for _ in range(n_seeds)
        ]
    return table


def result(table):
    n_seeds = len(next(iter(table.values())))
    runs = [make_run(s, [(f, cs[s]) for f, cs in table.items()]) for s in range(n_seeds)]
    return make_lime_result(runs=runs)


def drivers(table) -> set[str]:
    return {s.weight.feature for s in xai.summarize_features(result(table)) if s.is_main_driver}


# derandomize: the same examples on every run, so CI cannot fail by chance; a failure found
# once is pinned with @example below.
PROPERTY = settings(max_examples=1000, deadline=None, derandomize=True, suppress_health_check=[HealthCheck.too_slow])

# Found by the PR 21 review: with a Benjamini-Hochberg adjustment over the features over the
# share, doubling x0 pushed x1 below the share and made x0 a non-driver.
R5_REVIEW_CASE = {
    "x0": [0.5, 0.5, 0.8, 0.8, 2.0],
    "x1": [0.25] * 5,
    "x2": [0.83, -0.83, 0.83, -0.83, 0.83],
    "x3": [0.01] * 5,
    "x4": [0.01] * 5,
}


@PROPERTY
@given(coefficient_table(max_features=13), st.data())
def test_r1_equal_features_are_treated_alike(table, data):
    """R1: a copy of a feature (same coefficients in every seed) is a driver exactly when it is."""
    original = data.draw(st.sampled_from(sorted(table)))
    copied = {**table, "copy": list(table[original])}
    found = drivers(copied)
    assert (original in found) == ("copy" in found)


@PROPERTY
@given(coefficient_table(max_features=13), st.data(), st.sampled_from([1.0, 2.0, 4.0]))
def test_r2_no_skipping(table, data, factor):
    """R2: in one result, a feature with a driver's coefficients times a factor >= 1 is a driver too."""
    small, big = data.draw(st.lists(st.sampled_from(sorted(table)), min_size=2, max_size=2, unique=True))
    table = {**table, big: [factor * c for c in table[small]]}
    found = drivers(table)
    if small in found:
        assert big in found


@PROPERTY
@given(coefficient_table())
def test_r3_names_do_not_matter(table):
    """R3: renaming every feature (which also changes their sort order) changes nothing."""
    renamed = {f"z{99 - int(f[1:])}": cs for f, cs in table.items()}
    back = {f"x{99 - int(f[1:])}" for f in drivers(renamed)}
    assert back == drivers(table)


@PROPERTY
@given(coefficient_table(), st.sampled_from([2.0**k for k in range(-20, 21, 5)]))
def test_r4_scale_does_not_matter(table, factor):
    """R4: multiplying every coefficient by the same factor changes nothing."""
    scaled = {f: [factor * c for c in cs] for f, cs in table.items()}
    assert drivers(scaled) == drivers(table)


def _check_r5(table, driver, factor):
    if driver in drivers(table):
        grown = {**table, driver: [factor * c for c in table[driver]]}
        assert driver in drivers(grown)


@PROPERTY
@given(coefficient_table(), st.data(), st.sampled_from([2.0, 4.0, 16.0]))
def test_r5_bigger_never_hurts(table, data, factor):
    """R5: making a driver larger in every seed, everything else fixed, keeps it a driver."""
    _check_r5(table, data.draw(st.sampled_from(sorted(table))), factor)


def test_r5_the_review_case():
    assert "x0" in drivers(R5_REVIEW_CASE)
    _check_r5(R5_REVIEW_CASE, "x0", 2.0)


@PROPERTY
@given(coefficient_table())
def test_r6_a_feature_with_weight_zero_changes_nothing(table):
    """R6: adding a feature that is 0 in every seed changes nothing (enough features already)."""
    n_seeds = len(next(iter(table.values())))
    assert drivers({**table, "zero": [0.0] * n_seeds}) == drivers(table)


@PROPERTY
@given(coefficient_table())
def test_r6_a_feature_with_weight_zero_changes_no_fact(table):
    """R6 on the whole facts: a zero feature is not called "not reliable" and adds no caveat."""
    n_seeds = len(next(iter(table.values())))
    for audience in ("epidemiologist", "district_health_officer", "decision_maker"):
        before = build_xai_facts(result(table), audience)
        after = build_xai_facts(result({**table, "zero": [0.0] * n_seeds}), audience)
        assert after == before


@PROPERTY
@given(coefficient_table())
def test_r7_a_driver_keeps_its_sign_in_every_seed(table):
    """R7: a feature whose sign flips, or that is 0 in a seed, is never a driver."""
    for feature in drivers(table):
        cs = table[feature]
        assert all(c > 0 for c in cs) or all(c < 0 for c in cs)


@PROPERTY
@given(st.one_of(
    coefficient_table(min_features=1, max_features=xai.t.MIN_FEATURES - 1),
    coefficient_table(min_seeds=1, max_seeds=xai.t.MIN_RUNS - 1),
))
def test_r8_too_few_features_or_seeds_are_not_judged(table):
    """R8: with too few features with weight or seeds, main_drivers is None (not judged), never []."""
    facts = build_xai_facts(result(table), "epidemiologist")
    assert facts["main_drivers"] is None
    assert facts["n_unreliable_inputs"] is None and facts["unreliable_features"] is None
