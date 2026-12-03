"""Agent state for letter tests: fixture cases and strategies plus readings of the real MRI.

The MRI quotes are copied from inputs/mri_report.pdf, so checks against the PDF's own text
pass; the PDF reader's tests prove the reader returns these quotes.
"""

from duco.graph.nodes import stubs
from duco.schemas import (
    AgentState,
    ClaimCase,
    DocumentExtraction,
    DocumentKind,
    Extracted,
    Person,
    Recommendation,
    StrategyResult,
)
from tests.conftest import load_fixture

ACL = (
    "Complete tear of the anterior cruciate ligament in its mid-substance, with discontinuity "
    "of fibres and a lax, wavy residual stump."
)
MENISCUS = (
    "Oblique tear of the posterior horn of the medial meniscus extending to the inferior "
    "articular surface."
)
IMPRESSION = [
    "Complete tear of the anterior cruciate ligament, right knee.",
    "Oblique tear of the posterior horn of the medial meniscus, right knee.",
]


def _x(value: str, quote: str, source: str, page: int | None = None) -> Extracted[str]:
    return Extracted[str](
        value=value, evidence_quote=quote, source=source, page=page, confidence=1.0
    )


def mri_extraction() -> DocumentExtraction:
    src = "mri_report"
    return DocumentExtraction(
        doc_id=src,
        kind=DocumentKind.MRI_REPORT,
        fields={
            "patient_name": _x("Aarav Sen", "Patient: Aarav Sen", src, 1),
            "scan_date": _x("12/11/2026", "Date of scan: 12/11/2026", src, 1),
            "study": _x(
                "MRI RIGHT KNEE (non-contrast), 3.0 T",
                "MRI RIGHT KNEE (non-contrast), 3.0 T",
                src,
                1,
            ),
            "injury_date": _x("08/11/2026", "playing football on 08/11/2026", src, 1),
            "injury_mechanism": _x(
                "Twisting injury to the right knee while playing football",
                "Twisting injury to the right knee while playing football on 08/11/2026.",
                src,
                1,
            ),
        },
        findings=[
            _x(ACL, ACL, src, 1),
            _x(MENISCUS, MENISCUS, src, 1),
            *(_x(q, q, src, 2) for q in IMPRESSION),
        ],
        passes_agree=True,
        confidence=1.0,
    )


def estimate_extraction() -> DocumentExtraction:
    src = "surgeon_estimate"
    return DocumentExtraction(
        doc_id=src,
        kind=DocumentKind.SURGEON_ESTIMATE,
        fields={"treating_doctor": _x("Dr. Rohan Mehta", "Dr. Rohan Mehta", src)},
    )


def letter_state(*, with_readings: bool = True) -> AgentState:
    cases_data = load_fixture("extracted_cases.json")
    strategies = load_fixture("strategies.json")
    base = AgentState(
        run_id="letters",
        people=[Person.model_validate(p) for p in cases_data["people"]],
        cases=[ClaimCase.model_validate(c) for c in cases_data["cases"]],
    )
    coverage = stubs.fetch_coverage(base)["coverage"]
    extractions = (
        {"mri_report": mri_extraction(), "surgeon_estimate": estimate_extraction()}
        if with_readings
        else {}
    )
    return base.model_copy(
        update={
            "coverage": coverage,
            "strategies": [StrategyResult.model_validate(s) for s in strategies["strategies"]],
            "recommendation": Recommendation.model_validate(strategies["recommendation"]),
            "extractions": extractions,
        }
    )
