"""The shared check and routing helpers every node uses, plus the end of the graph.

`checked` records a check's outcome against the producer that made the input; the routers
return (next node, reason) and the graph traces both.
"""

from typing import Any

from duco.graph.trace import note
from duco.schemas import (
    AgentState,
    CareSetting,
    ClaimCase,
    Intent,
    TraceEventType,
    ValidationIssue,
)

Update = dict[str, Any]


def final_answer(state: AgentState) -> Update:
    return {}


def checked(state: AgentState, producer: str, issues: list[ValidationIssue]) -> Update:
    """Record a check's outcome; a failure counts one more attempt against `producer`."""
    if not issues:
        return {"validation_errors": []}
    attempt = state.retries.get(producer, 0) + 1
    return {
        "validation_errors": issues,
        "failed_step": producer,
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
