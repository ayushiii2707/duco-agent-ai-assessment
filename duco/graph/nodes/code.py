"""Clinical coding nodes: retrieve-then-rank per claim, then the deterministic checks.

`clinical_code` hands the coder's errors to `verify_codes` through `validation_errors`, each
prefixed with its claim id, so a retry re-codes only the claims that failed, with their hints.
Specificity the documents don't state (evaluation complexity, for example) is a warning: the
code is kept at lower confidence and the note goes to the trace, as the letter critic does.
"""

from typing import Any

from duco import llm
from duco.clinical.coder import Chooser, code_case
from duco.clinical.validate import check_case
from duco.graph.nodes.routing import checked
from duco.graph.trace import note
from duco.schemas import (
    AgentState,
    ClaimCase,
    DocumentExtraction,
    Extracted,
    TraceEventType,
    ValidationIssue,
)

Update = dict[str, Any]
EVIDENCE_FIELDS = ("diagnosis", "procedure")
"""Besides an MRI's findings, the bill fields that state what was treated and why."""


def case_evidence(
    case: ClaimCase, extractions: dict[str, DocumentExtraction]
) -> list[Extracted[str]]:
    """Verbatim findings and diagnosis text from the claim's own documents, nothing else."""
    evidence = []
    for doc_id in case.source_doc_ids:
        extraction = extractions.get(doc_id)
        if extraction is None:
            continue
        evidence += [f for f in extraction.findings if f.value]
        evidence += [
            extraction.fields[name]
            for name in EVIDENCE_FIELDS
            if name in extraction.fields and extraction.fields[name].value
        ]
    return evidence


def _claim_of(issue: ValidationIssue, claim_ids: list[str]) -> str | None:
    return next((c for c in claim_ids if issue.message.startswith((f"{c}:", f"{c}/"))), None)


def clinical_code(state: AgentState, *, chooser: Chooser) -> Update:
    claim_ids = [c.claim_id for c in state.cases]
    retry: dict[str, list[str]] = {}
    for issue in state.validation_errors:
        claim = _claim_of(issue, claim_ids)
        if issue.retryable and claim is not None:
            retry.setdefault(claim, []).append(issue.hint or issue.message)
    redo = set(retry) if retry else set(claim_ids)

    cases, errors, events = [], [], []
    for case in state.cases:
        if case.claim_id not in redo:
            cases.append(case)
            continue
        try:
            result = code_case(
                case, case_evidence(case, state.extractions), chooser, retry.get(case.claim_id, [])
            )
        except llm.LLMError as exc:
            cases.append(case)
            errors.append(
                ValidationIssue(
                    node="verify_codes",
                    check="coder_unavailable",
                    message=f"{case.claim_id}: coding LLM unavailable ({exc})",
                    retryable=False,
                )
            )
            continue
        cases.append(result.case)
        events += result.trace
        # Claim-level checks are verify_codes' job; keep only the errors about the choices.
        claim_level = check_case(result.case)
        errors += [
            e.model_copy(update={"message": f"{case.claim_id}: {e.message}"})
            for e in result.errors
            if e not in claim_level
        ]
        events += [
            note(TraceEventType.DECISION, f"{case.claim_id}: flagged for review: {r.message}")
            for r in result.review
        ]
    return {"cases": cases, "validation_errors": errors, "trace": events}


def verify_codes(state: AgentState) -> Update:
    """The coder's errors about its choices, plus the claim-level checks on every claim."""
    issues = list(state.validation_errors)
    for case in state.cases:
        issues += check_case(case)
    return checked(state, "clinical_code", issues)
