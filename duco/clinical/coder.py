"""Retrieve-then-rank coding of one claim (PLAN §5.4).

1. Retrieve candidates from the local tables for each line item and each finding.
2. The LLM picks among those candidates only (`CodingDecision`).
3. Every pick is checked deterministically; failures come back as errors with a hint.
4. Valid picks are applied to the claim. WHO ICD-10 codes are derived from the table,
   never chosen by the model. Confidence comes from the checks, not from the model.
"""

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

from duco import llm
from duco.clinical.codes import Candidate, lookup, retrieve
from duco.clinical.validate import check_case, check_choice
from duco.graph.trace import note
from duco.schemas import (
    ClaimCase,
    CodeAssignment,
    CodeChoice,
    CodeSystem,
    CodingDecision,
    Extracted,
    Severity,
    TraceEvent,
    TraceEventType,
    ValidationIssue,
)

SYSTEM_PROMPT = """\
You are a certified clinical coder preparing an Indian health insurance claim.
Choose codes ONLY from the candidate lists given for each item. Never code from memory.
- Code exactly what the documents state. Never infer laterality, severity, chronicity or
  tear pattern.
- For every line item, choose exactly one CPT code (system "cpt") and the ICD-10-CM code(s)
  (system "icd10cm") that justify that procedure, each with that line's line_id.
- One code per diagnosis. Never list sibling codes or alternatives.
- A code marked [secondary only] may accompany the primary diagnosis, never replace it.
- If the documents don't state the specificity a code needs, still choose the best-supported
  candidate and name it in needs_human_review with the reason.
- evidence_quote must be copied verbatim from the evidence or line description shown.
- Do not choose WHO ICD-10 codes; they are derived from ICD-10-CM.
"""

Chooser = Callable[[str, list[dict[str, Any]]], CodingDecision]


def llm_chooser(system: str, content: list[dict[str, Any]]) -> CodingDecision:
    return llm.structured(system=system, content=content, schema=CodingDecision)


@dataclass(frozen=True)
class CodingRequest:
    case: ClaimCase
    evidence: list[Extracted[str]]
    procedure_candidates: dict[str, list[Candidate]]
    """Keyed by line_id."""
    diagnosis_candidates: list[Candidate]

    @property
    def retrieved(self) -> set[tuple[CodeSystem, str]]:
        cpt = {
            (CodeSystem.CPT, c.entry.code)
            for candidates in self.procedure_candidates.values()
            for c in candidates
        }
        icd = {(CodeSystem.ICD10CM, c.entry.code) for c in self.diagnosis_candidates}
        return cpt | icd

    @property
    def evidence_texts(self) -> list[str]:
        return [e.value for e in self.evidence if e.value] + [
            item.description for item in self.case.line_items
        ]


def build_request(case: ClaimCase, evidence: list[Extracted[str]]) -> CodingRequest:
    procedures = {
        item.line_id: retrieve(CodeSystem.CPT, item.description, k=3) for item in case.line_items
    }
    best: dict[str, Candidate] = {}
    for finding in evidence:
        for candidate in retrieve(CodeSystem.ICD10CM, finding.value or "", k=4):
            current = best.get(candidate.entry.code)
            if current is None or candidate.score > current.score:
                best[candidate.entry.code] = candidate
    diagnoses = sorted(best.values(), key=lambda c: (-c.score, c.entry.code))
    return CodingRequest(case, evidence, procedures, diagnoses)


def _describe(candidate: Candidate) -> str:
    entry = candidate.entry
    tags = [t for t in (entry.laterality, "secondary only" if entry.secondary_only else "") if t]
    suffix = f" [{', '.join(tags)}]" if tags else ""
    return f"{entry.code}: {entry.title}{suffix}"


def render_prompt(request: CodingRequest, hints: Iterable[str] = ()) -> list[dict[str, Any]]:
    case = request.case
    lines = [f"Claim {case.claim_id} ({case.setting}): {case.description}", "", "Evidence:"]
    for i, finding in enumerate(request.evidence, start=1):
        page = f", page {finding.page}" if finding.page else ""
        lines.append(f'[E{i}] {finding.source}{page}: "{finding.value}"')
    lines += ["", "Line items:"]
    source = case.source_doc_ids[0] if case.source_doc_ids else ""
    for item in case.line_items:
        lines.append(f'- line_id {item.line_id} ({source}): "{item.description}"')
        candidates = request.procedure_candidates[item.line_id]
        lines += [f"    CPT candidate {_describe(c)}" for c in candidates] or ["    (none)"]
    lines += ["", "ICD-10-CM candidates for the diagnoses:"]
    lines += [f"- {_describe(c)}" for c in request.diagnosis_candidates] or ["- (none)"]
    fixes = list(hints)
    if fixes:
        lines += ["", "Your previous choices failed these checks; fix them:"]
        lines += [f"- {fix}" for fix in fixes]
    return [llm.text_block("\n".join(lines))]


@dataclass
class CodingResult:
    case: ClaimCase
    assignments: list[CodeAssignment]
    errors: list[ValidationIssue] = field(default_factory=list)
    """Retryable: send the hints back through retrieval and the LLM."""
    review: list[ValidationIssue] = field(default_factory=list)
    """For a human: specificity the documents don't state."""
    trace: list[TraceEvent] = field(default_factory=list)


def _assignment(choice: CodeChoice, flagged: bool) -> CodeAssignment:
    entry = lookup(choice.system, choice.code)
    assert entry is not None  # only called for choices that passed check_choice
    return CodeAssignment(
        system=choice.system,
        code=choice.code,
        description=entry.title,
        line_id=choice.line_id,
        evidence_quote=choice.evidence_quote,
        source=choice.source,
        confidence=0.5 if flagged else 1.0,
        rationale=choice.rationale,
    )


def apply_codes(case: ClaimCase, assignments: list[CodeAssignment]) -> ClaimCase:
    """Write the chosen codes onto the line items, deriving WHO codes from ICD-10-CM."""
    items = []
    for item in case.line_items:
        mine = [a for a in assignments if a.line_id in (item.line_id, None)]
        cpt = next((a.code for a in mine if a.system is CodeSystem.CPT), None)
        icd = [a.code for a in mine if a.system is CodeSystem.ICD10CM]
        icd = sorted(dict.fromkeys(icd), key=lambda c: lookup(CodeSystem.ICD10CM, c).secondary_only)
        who = [lookup(CodeSystem.ICD10CM, c).who_equivalent for c in icd]
        items.append(
            item.model_copy(
                update={
                    "cpt": cpt,
                    "icd10cm": icd,
                    "who_icd10": list(dict.fromkeys(w for w in who if w)),
                }
            )
        )
    return case.model_copy(update={"line_items": items, "code_assignments": assignments})


def code_case(
    case: ClaimCase,
    evidence: list[Extracted[str]],
    chooser: Chooser = llm_chooser,
    hints: Iterable[str] = (),
) -> CodingResult:
    """Code one claim. `hints` come from a failed earlier attempt and are added to the prompt."""
    request = build_request(case, evidence)
    trace = [
        note(
            TraceEventType.TOOL_CALL,
            "retrieved code candidates from local tables",
            claim_id=case.claim_id,
            procedures={
                k: [c.entry.code for c in v] for k, v in request.procedure_candidates.items()
            },
            diagnoses=[c.entry.code for c in request.diagnosis_candidates],
        )
    ]
    decision = chooser(SYSTEM_PROMPT, render_prompt(request, hints))
    trace.append(
        note(TraceEventType.TOOL_CALL, "coding LLM chose codes", choices=len(decision.choices))
    )

    errors: list[ValidationIssue] = []
    review = [
        ValidationIssue(
            node="verify_codes",
            check="llm_review",
            message=text,
            severity=Severity.WARNING,
            retryable=False,
        )
        for text in decision.needs_human_review
    ]
    assignments = []
    line_ids = {item.line_id for item in case.line_items}
    for choice in decision.choices:
        issues = check_choice(
            choice,
            retrieved=request.retrieved,
            evidence=request.evidence_texts,
            line_ids=line_ids,
        )
        choice_errors = [i for i in issues if i.severity is Severity.ERROR]
        choice_warnings = [i for i in issues if i.severity is Severity.WARNING]
        errors += choice_errors
        review += choice_warnings
        if not choice_errors:
            flagged = bool(choice_warnings) or any(
                choice.code in t for t in decision.needs_human_review
            )
            assignments.append(_assignment(choice, flagged))

    coded = apply_codes(case, assignments)
    errors += check_case(coded)
    trace.append(
        note(
            TraceEventType.DECISION,
            "coding checks: "
            + ("passed" if not errors else f"{len(errors)} error(s), retry with hints"),
            errors=[e.message for e in errors],
            review=[r.message for r in review],
        )
    )
    return CodingResult(coded, assignments, errors, review, trace)
