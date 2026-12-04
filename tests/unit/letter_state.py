"""Agent state for letter tests: fixture cases and strategies plus readings of the real MRI.

The readings live in tests/fixtures/readings.json, which the stub readers also return. Their
MRI quotes are copied from inputs/mri_report.pdf, so checks against the PDF's own text pass;
the PDF reader's tests prove the reader returns these quotes.
"""

from duco.graph.nodes import stubs
from duco.schemas import (
    AgentState,
    ClaimCase,
    DocumentExtraction,
    Person,
    Recommendation,
    StrategyResult,
)
from tests.conftest import load_fixture


def readings() -> dict[str, DocumentExtraction]:
    data = load_fixture("readings.json")["extractions"]
    return {e["doc_id"]: DocumentExtraction.model_validate(e) for e in data}


def mri_extraction() -> DocumentExtraction:
    return readings()["mri_report"]


def estimate_extraction() -> DocumentExtraction:
    return readings()["surgeon_estimate"]


ACL = mri_extraction().findings[0].evidence_quote


def letter_state(*, with_readings: bool = True) -> AgentState:
    cases_data = load_fixture("extracted_cases.json")
    strategies = load_fixture("strategies.json")
    base = AgentState(
        run_id="letters",
        people=[Person.model_validate(p) for p in cases_data["people"]],
        cases=[ClaimCase.model_validate(c) for c in cases_data["cases"]],
    )
    coverage = stubs.fetch_coverage(base)["coverage"]
    return base.model_copy(
        update={
            "coverage": coverage,
            "strategies": [StrategyResult.model_validate(s) for s in strategies["strategies"]],
            "recommendation": Recommendation.model_validate(strategies["recommendation"]),
            "extractions": readings() if with_readings else {},
        }
    )
