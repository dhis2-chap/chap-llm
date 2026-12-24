"""The team's terms behind each fact, collected from one module per result type.

The one source of the team's terms is ``terminology.yaml`` in dhis2-chap/user-stories.
chap-core keeps a synced copy (``chap_core.terminology``), and chap-llm reads that copy;
it never syncs the file itself.

Each result type has its own module, ``<result type>/terms.py``, with two tables:
``TERM_FOR_FIELD`` (field name in the facts -> term id, or None) and ``TERM_FOR_CAVEAT``
(caveat code -> term id, or None). Register the module in ``TERM_MODULES`` with one line.
The tests in ``tests/facts/test_terms.py`` check every registered module.
"""

from __future__ import annotations

from types import ModuleType

from chap_llm.contracts.result_type import ResultType
from chap_llm.facts.evaluation import terms as evaluation_terms
from chap_llm.facts.xai import terms as xai_terms

# Result type -> its terms module. A result type with no entry is not built yet.
TERM_MODULES: dict[ResultType, ModuleType] = {
    "evaluation": evaluation_terms,
    "xai": xai_terms,
}

# The evaluation tables, under the names other code already imports.
TERM_FOR_FIELD = evaluation_terms.TERM_FOR_FIELD
TERM_FOR_CAVEAT = evaluation_terms.TERM_FOR_CAVEAT

# Terms merged in dhis2-chap/user-stories#54 (2026-12-16) that chap-core's synced copy
# does not have yet. Remove an id here once chap-core's terminology sync pull request
# with it is merged and the local chap-core is updated; a test says when.
WAITING_FOR_CHAP_CORE_SYNC: frozenset[str] = frozenset({
    "outbreak",
    "outbreak-threshold",
    "signal",
    "signal-policy",
    "false-alarm",
    "missed-outbreak",
    "sensitivity",
    "specificity",
})


def term_ids() -> set[str]:
    """Every term id the facts of any result type refer to."""
    return {
        term
        for module in TERM_MODULES.values()
        for term in [*module.TERM_FOR_FIELD.values(), *module.TERM_FOR_CAVEAT.values()]
        if term is not None
    }
