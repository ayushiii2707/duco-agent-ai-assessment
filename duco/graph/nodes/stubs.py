"""Stub nodes that return fixture data so the graph runs end to end before the real nodes exist.

Each stub has the signature and output of the real node it stands in for; replace them one
at a time. The verify nodes already run their cheapest deterministic check, so the retry
routing is exercised from day one.
"""

import json
from datetime import UTC, datetime
from functools import cache
from itertools import permutations
from typing import Any

from duco.config import REPO_ROOT
from duco.graph.trace import note
from duco.insurers import load_plan_schedules
from duco.schemas import (
    Accumulators,
    AgentState,
    CareSetting,
    ChecklistResult,
    ClaimCase,
    Coverage,
    DocumentExtraction,
    Intent,
    LetterSection,
    LetterStatus,
    NetworkStatus,
    Ordering,
    Person,
    PreAuthLetter,
    Recommendation,
    SourceDocument,
    StrategyResult,
    TaskPlan,
    TraceEventType,
    ValidationIssue,
)

FIXTURES = REPO_ROOT / "tests" / "fixtures"
Update = dict[str, Any]


@cache
def _fixture(name: str) -> dict[str, Any]:
    return json.loads((FIXTURES / name).read_text())


def _stub_note(source: str) -> Any:
    return note(TraceEventType.DECISION, f"stub: {source}", stub=True)


def intake_router(state: AgentState) -> Update:
    plan = state.task_plan or TaskPlan(
        intents=list(Intent),
        people=["Priya Sen", "Aarav Sen"],
        claims_mentioned=["Priya's physiotherapy", "Aarav's knee surgery"],
        briefing_languages=["en", "hi"],
        rationale="stub: default plan covering every output in the brief",
    )
    people = [Person.model_validate(p) for p in _fixture("extracted_cases.json")["people"]]
    return {
        "task_plan": plan,
        "people": people,
        "trace": [
            _stub_note("task plan"),
            note(TraceEventType.DECISION, "intents", intents=plan.intents),
        ],
    }


def extract(state: AgentState) -> Update:
    data = _fixture("extracted_cases.json")
    readings = _fixture("readings.json")["extractions"]
    return {
        "documents": [SourceDocument.model_validate(d) for d in data["documents"]],
        "cases": [ClaimCase.model_validate(c) for c in data["cases"]],
        "extractions": {e["doc_id"]: DocumentExtraction.model_validate(e) for e in readings},
        "trace": [_stub_note("extracted_cases.json and readings.json")],
    }


def verify_extraction(state: AgentState) -> Update:
    issues = [
        ValidationIssue(
            node="verify_extraction",
            check="line_items_sum_to_total",
            message=f"{case.claim_id}: line items {case.line_items_total_paise} paise "
            f"!= stated total {case.total_paise} paise",
            hint="re-read the line item amounts and the stated total",
        )
        for case in state.cases
        if case.line_items_total_paise != case.total_paise
    ]
    return checked(state, "extract", issues)


def clinical_code(state: AgentState) -> Update:
    return {"trace": [_stub_note("codes already on the fixture line items")]}


def verify_codes(state: AgentState) -> Update:
    issues = [
        ValidationIssue(
            node="verify_codes",
            check="every_line_item_coded",
            message=f"{case.claim_id}/{item.line_id} has no CPT or ICD-10-CM code",
        )
        for case in state.cases
        for item in case.line_items
        if not (item.cpt and item.icd10cm)
    ]
    return checked(state, "clinical_code", issues)


def fetch_coverage(state: AgentState) -> Update:
    coverage = {}
    providers = {case.provider.provider_id for case in state.cases}
    for policy_id, schedule in load_plan_schedules().items():
        coverage[policy_id] = Coverage(
            policy_id=policy_id,
            schedule=schedule,
            accumulators=Accumulators(policy_id=policy_id),
            eligible_person_ids=[m.person_id for m in schedule.members],
            network_status={
                p: NetworkStatus.IN_NETWORK
                if p in schedule.network_provider_ids
                else NetworkStatus.OUT_OF_NETWORK
                for p in providers
            },
            fetched_at=datetime.now(UTC),
        )
    return {"coverage": coverage, "trace": [_stub_note("plan JSONs with fresh accumulators")]}


def plan_orderings(state: AgentState) -> Update:
    policies = sorted(state.coverage)
    orderings = [
        Ordering(claim_id=case.claim_id, sequence=list(sequence))
        for case in state.cases
        for sequence in permutations(policies)
    ]
    return {"candidate_orderings": orderings}


def adjudicate(state: AgentState) -> Update:
    data = _fixture("strategies.json")
    return {
        "strategies": [StrategyResult.model_validate(s) for s in data["strategies"]],
        "recommendation": Recommendation.model_validate(data["recommendation"]),
        "trace": [_stub_note("strategies.json")],
    }


def validate_math(state: AgentState) -> Update:
    issues = [
        ValidationIssue(
            node="validate_math",
            check="payments_plus_oop_equals_billed",
            message=f"{strategy.strategy_id}/{adj.claim_id} does not balance",
        )
        for strategy in state.strategies
        for adj in strategy.adjudications
        if sum(step.paid_paise for step in adj.steps) + adj.member_oop_paise != adj.billed_paise
    ]
    return checked(state, "adjudicate", issues)


def human_review(state: AgentState) -> Update:
    return {
        "trace": [
            note(
                TraceEventType.INTERRUPT,
                "stub: retries exhausted; a human would review here",
                issues=[i.message for i in state.validation_errors],
            )
        ]
    }


def draft_letter(state: AgentState) -> Update:
    letters = [
        PreAuthLetter(
            policy_id=policy_id,
            claim_id=case.claim_id,
            sections=[
                LetterSection(key="stub", title="Pre-authorization request", body="[stub letter]")
            ],
        )
        for case in _planned_admissions(state)
        for policy_id in sorted(state.coverage)
    ]
    return {"letters": letters, "trace": [_stub_note("placeholder letters")]}


def critique_letter(state: AgentState) -> Update:
    letters = [
        letter.model_copy(update={"checklist_results": [ChecklistResult(item="stub", passed=True)]})
        for letter in state.letters
    ]
    return {"letters": letters, **checked(state, "draft_letter", [])}


def approval_gate(state: AgentState) -> Update:
    letters = [
        letter.model_copy(update={"status": LetterStatus.APPROVED}) for letter in state.letters
    ]
    return {"letters": letters, "trace": [_stub_note("auto-approved; no interrupt yet")]}


def submit_preauth(state: AgentState) -> Update:
    letters = [
        letter.model_copy(
            update={
                "status": LetterStatus.SUBMITTED,
                "reference": f"STUB-{letter.policy_id}-{letter.claim_id}",
            }
        )
        for letter in state.letters
    ]
    return {"letters": letters, "trace": [_stub_note("no insurer API yet")]}


def handle_query(state: AgentState) -> Update:
    queries = [q.model_copy(update={"answered": True}) for q in state.queries]
    return {"queries": queries}


def render_outputs(state: AgentState) -> Update:
    return {"trace": [_stub_note("no output files yet")]}


def final_answer(state: AgentState) -> Update:
    return {}


def checked(state: AgentState, producer: str, issues: list[ValidationIssue]) -> Update:
    """Record a check's outcome; a failure counts one more attempt against `producer`."""
    if not issues:
        return {"validation_errors": []}
    attempt = state.retries.get(producer, 0) + 1
    return {
        "validation_errors": issues,
        "retries": {producer: attempt},
        "trace": [
            note(
                TraceEventType.RETRY,
                f"{len(issues)} issue(s) from {producer}",
                attempt=attempt,
                issues=[i.message for i in issues],
            )
        ],
    }


def _planned_admissions(state: AgentState) -> list[ClaimCase]:
    return [
        case
        for case in state.cases
        if case.setting is CareSetting.INPATIENT and case.planned_date is not None
    ]


# --- Routers: return (next node, reason); the graph traces both ----------------------

MAX_RETRIES = 2


def route_after_check(retry_node: str):
    """Pass, retry the producing node, or escalate to a human once retries are spent."""

    def route(state: AgentState) -> tuple[str, str]:
        if not state.validation_errors:
            return "pass", "all checks passed"
        final = [i for i in state.validation_errors if not i.retryable]
        if final:
            return "human_review", f"{len(final)} issue(s) that a retry cannot fix"
        if state.retries.get(retry_node, 0) <= MAX_RETRIES:
            return "retry", f"{len(state.validation_errors)} issue(s); retrying {retry_node}"
        return "human_review", f"{retry_node} failed after {MAX_RETRIES} retries"

    return route


def needs_preauth(state: AgentState) -> tuple[str, str]:
    plan = state.task_plan
    if plan is None or Intent.PREAUTH_LETTERS not in plan.intents:
        return "no", "pre-auth letters were not requested"
    if not _planned_admissions(state):
        return "no", "no planned inpatient admission needs pre-authorization"
    return "yes", "planned inpatient admission and letters requested"


def route_after_critique(state: AgentState) -> tuple[str, str]:
    return route_after_check("draft_letter")(state)


def route_after_submit(state: AgentState) -> tuple[str, str]:
    if any(not q.answered for q in state.queries):
        return "query", "insurer raised a query"
    return "done", "no open insurer queries"
