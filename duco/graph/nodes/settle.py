"""Settlement nodes: coverage from the insurers' API, IRDAI orderings, the COB engine, invariants.

The insurer client is passed in by the graph builder rather than kept in state, so state
stays serialisable and one client (with its retry policy and call log) serves the whole run.
"""

from typing import Any

from duco.cob.invariants import check_strategy
from duco.cob.money import format_inr
from duco.cob.optimizer import optimize
from duco.cob.orderings import irdai_orderings, naic_first
from duco.cob.settlement import IRDAI, Rules
from duco.graph.nodes.routing import checked
from duco.graph.trace import note
from duco.insurers.client import InsurerClient, InsurerError
from duco.schemas import AgentState, TraceEventType, ValidationIssue

Update = dict[str, Any]


def calls_since(insurer: InsurerClient, start: int) -> list[Any]:
    return [
        note(record.trace_event, record.trace_reason, **record.trace_detail())
        for record in insurer.calls[start:]
    ]


def fetch_coverage(state: AgentState, *, insurer: InsurerClient) -> Update:
    """Eligibility, accumulators and network status for every policy, from the insurer."""
    people = sorted({case.patient_id for case in state.cases})
    providers = sorted({case.provider.provider_id for case in state.cases})
    start = len(insurer.calls)
    coverage, issues, decisions = {}, [], []
    for policy_id in sorted(insurer.schedules):
        try:
            found = insurer.fetch_coverage(policy_id, people, providers)
        except InsurerError as exc:
            issues.append(exc.to_issue("fetch_coverage"))
            continue
        if not found.eligible_person_ids:
            # A policy in force for nobody on these claims cannot pay: leave it out of settlement.
            decisions.append(
                note(
                    TraceEventType.DECISION,
                    f"{policy_id} is not in force for {', '.join(people)}: left out of settlement",
                    policy_id=policy_id,
                )
            )
            continue
        coverage[policy_id] = found
    if not coverage and not issues:
        issues.append(
            ValidationIssue(
                node="fetch_coverage",
                check="no_policy_in_force",
                message="no policy is in force for the people on these claims",
                retryable=False,
            )
        )
    result = checked(state, "fetch_coverage", issues)
    return {
        **result,
        "coverage": coverage,
        "trace": calls_since(insurer, start) + decisions + result.get("trace", []),
    }


def plan_orderings(state: AgentState, *, rules: Rules = IRDAI) -> Update:
    """Every payer order IRDAI allows per claim: any insurer covering the patient may go first.

    Under the US comparator the same orders are simulated and NAIC §6D(1)'s is named.
    """
    schedules = {p: c.schedule for p, c in state.coverage.items()}
    orderings, events = [], []
    for case in state.cases:
        options = irdai_orderings(case, schedules, rules.framework)
        orderings += options
        detail: dict[str, Any] = {"orders": [o.sequence for o in options]}
        reason = f"{case.claim_id}: {len(options)} legal payer order(s)"
        if rules.comparator:
            detail["naic_first"] = naic_first(case, schedules)
            reason = (
                f"{case.claim_id}: US comparator, {len(options)} order(s) simulated; "
                f"NAIC §6D(1) puts {detail['naic_first'] or 'no single plan'} first"
            )
        events.append(note(TraceEventType.DECISION, reason, **detail))
    return {"candidate_orderings": orderings, "trace": events}


def adjudicate(state: AgentState, *, rules: Rules = IRDAI) -> Update:
    """Simulate every combination of orders on the engine and rank them."""
    schedules = {p: c.schedule for p, c in state.coverage.items()}
    start = {p: c.accumulators for p, c in state.coverage.items()}
    try:
        strategies, recommendation = optimize(state.cases, schedules, start, rules)
    except ValueError as exc:
        issue = ValidationIssue(
            node="adjudicate", check="no_covering_policy", message=str(exc), retryable=False
        )
        return {"strategies": [], "recommendation": None, "validation_errors": [issue]}
    best = strategies[0]
    return {
        "strategies": strategies,
        "recommendation": recommendation,
        "trace": [
            note(
                TraceEventType.TOOL_CALL,
                f"COB engine ran {len(strategies)} strategies under {rules.framework}",
                strategies=[s.strategy_id for s in strategies],
                framework=rules.framework,
                non_duplication=sorted(rules.non_duplication),
            ),
            note(
                TraceEventType.DECISION,
                f"recommend {best.strategy_id}: you pay {format_inr(best.upfront_cash_paise)} "
                f"first, {format_inr(best.total_oop_paise)} in the end",
                reasons=best.rank_reasons,
            ),
        ],
    }


def validate_math(state: AgentState) -> Update:
    """Every strategy must satisfy the invariants. The engine is deterministic, so a
    failure cannot be fixed by running it again: it goes straight to a person."""
    if any(i.node == "adjudicate" for i in state.validation_errors):
        return checked(state, "adjudicate", state.validation_errors)
    schedules = {p: c.schedule for p, c in state.coverage.items()}
    start = {p: c.accumulators for p, c in state.coverage.items()}
    issues = [
        issue.model_copy(update={"node": "validate_math", "retryable": False})
        for strategy in state.strategies
        for issue in check_strategy(strategy, schedules, start)
    ]
    if not state.strategies:
        issues.append(
            ValidationIssue(
                node="validate_math",
                check="no_strategy",
                message="the engine produced no strategy",
                retryable=False,
            )
        )
    result = checked(state, "adjudicate", issues)
    if not issues:
        result["trace"] = [
            note(
                TraceEventType.TOOL_CALL,
                f"invariants hold for all {len(state.strategies)} strategies",
            )
        ]
    return result
