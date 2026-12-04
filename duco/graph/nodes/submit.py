"""Approval, then filing with the insurers (PLAN §5.1, §5.2 human-in-the-loop, §5.5).

Nothing reaches an insurer until a person approves the whole filing plan at `approval_gate`,
a LangGraph interrupt: the run pauses there and resumes with `Command(resume=answer)`.

The plan files every claim up to the planned admission in date-of-service order, first payer
before second. Order matters because an earlier claim credits the deductible and limits the
later one is settled against: the insurer only applies the deductible Priya's physio claim
already met once that claim has reached it, so the physio claim goes first.
"""

from typing import Any

from langgraph.types import interrupt
from pydantic import ValidationError

from duco.cob.money import format_inr
from duco.graph.nodes.stubs import MAX_RETRIES, checked
from duco.graph.trace import note
from duco.outputs.sankey import chosen_strategy
from duco.schemas import (
    AgentState,
    ApprovalDecision,
    CareSetting,
    ClaimCase,
    InsurerSubmission,
    LetterStatus,
    SubmissionStatus,
    TraceEventType,
    ValidationIssue,
)

Update = dict[str, Any]


def _when(case: ClaimCase):
    return case.planned_date or min(case.service_dates)


def _needs_preauth(case: ClaimCase) -> bool:
    return case.setting is CareSetting.INPATIENT and case.planned_date is not None


def plan_submissions(state: AgentState) -> list[InsurerSubmission]:
    """Every claim up to the last planned admission, in date order, each payer in turn.

    Amounts are the engine's for the recommended strategy; the insurers' answers are checked
    against them when they come back.
    """
    cases = {case.claim_id: case for case in state.cases}
    admissions = [case for case in cases.values() if _needs_preauth(case)]
    if not admissions or not state.strategies:
        return []
    last = max(_when(case) for case in admissions)
    strategy = chosen_strategy(state)
    adjudications = sorted(
        strategy.adjudications, key=lambda a: (_when(cases[a.claim_id]), a.claim_id)
    )
    plan = []
    for adj in adjudications:
        case = cases[adj.claim_id]
        if _when(case) > last:
            continue
        for step in adj.steps:
            plan.append(
                InsurerSubmission(
                    claim_id=case.claim_id,
                    policy_id=step.policy_id,
                    use="preauthorization" if _needs_preauth(case) else "claim",
                    position=step.position,
                    payer_sequence=adj.ordering.sequence,
                    # The bill or estimate; supporting reports go when an insurer asks.
                    attachments=case.source_doc_ids[:1],
                    expected_paid_paise=step.paid_paise,
                )
            )
    return plan


def approval_request(state: AgentState, plan: list[InsurerSubmission]) -> dict[str, Any]:
    """What the person sees at the gate: what will be sent, to whom, and what is still open."""
    return {
        "question": "Send these claims and pre-authorizations to the insurers, in this order?",
        "submissions": [
            {
                "claim_id": s.claim_id,
                "policy_id": s.policy_id,
                "use": s.use,
                "position": s.position,
                "expected_paid": format_inr(s.expected_paid_paise),
                "attachments": s.attachments,
            }
            for s in plan
        ],
        "letters": [
            {
                "policy_id": letter.policy_id,
                "claim_id": letter.claim_id,
                "open_items": [r.item for r in letter.checklist_results if not r.passed],
            }
            for letter in state.letters
        ],
        "answer_with": {"approved": "true or false", "approver": "name", "note": "optional"},
    }


def approval_gate(state: AgentState) -> Update:
    """Pause for a person. Runs again from the top on resume, so nothing here has side effects."""
    plan = state.submissions or plan_submissions(state)
    answer = interrupt(approval_request(state, plan))
    try:
        decision = ApprovalDecision.model_validate(answer)
    except ValidationError as exc:
        issue = ValidationIssue(
            node="approval_gate",
            check="approval_unreadable",
            message=f"the approval answer was not understood: {exc.errors()[0]['msg']}",
            hint='answer with {"approved": true} or {"approved": false}',
        )
        result = checked(state, "approval_gate", [issue])
        resumed = note(TraceEventType.RESUME, "resumed with an unreadable answer", answer=answer)
        return {**result, "submissions": plan, "trace": [resumed, *result["trace"]]}

    who = decision.approver or "a person"
    verdict = "approved" if decision.approved else "declined"
    events = [
        note(
            TraceEventType.RESUME,
            f"{who} {verdict} sending {len(plan)} submission(s)",
            approver=decision.approver,
            note=decision.note,
        )
    ]
    letters = state.letters
    if decision.approved:
        plan = [s.model_copy(update={"status": SubmissionStatus.APPROVED}) for s in plan]
        letters = [
            letter.model_copy(update={"status": LetterStatus.APPROVED}) for letter in letters
        ]
    return {
        "approval": decision,
        "submissions": plan,
        "letters": letters,
        "validation_errors": [],
        "trace": events,
    }


def route_after_approval(state: AgentState) -> tuple[str, str]:
    if state.validation_errors:
        if state.retries.get("approval_gate", 0) <= MAX_RETRIES:
            return "ask_again", "the answer was not understood; asking again"
        return "human_review", "no usable approval answer"
    if state.approval is not None and state.approval.approved:
        return "submit", "a person approved the filing plan"
    return "declined", "a person declined; nothing is sent and the letters stay drafts"
