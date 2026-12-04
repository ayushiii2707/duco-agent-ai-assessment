"""Approval, then filing with the insurers (PLAN §5.1, §5.2 human-in-the-loop, §5.5).

Nothing reaches an insurer until a person approves the whole filing plan at `approval_gate`,
a LangGraph interrupt: the run pauses there and resumes with `Command(resume=answer)`.

The plan files every claim up to the planned admission in date-of-service order, first payer
before second. Order matters because an earlier claim credits the deductible and limits the
later one is settled against: the insurer only applies the deductible Priya's physio claim
already met once that claim has reached it, so the physio claim goes first.
"""

from dataclasses import dataclass, field
from typing import Any

from langgraph.types import interrupt
from pydantic import ValidationError

from duco.cob.money import format_inr
from duco.graph.nodes.routing import MAX_RETRIES, checked
from duco.graph.nodes.settle import calls_since
from duco.graph.trace import note
from duco.insurers.client import (
    ClaimDecision,
    ClaimSubmission,
    DecisionStatus,
    InsurerClient,
    InsurerError,
)
from duco.outputs.sankey import chosen_strategy
from duco.schemas import (
    AgentState,
    ApprovalDecision,
    CareSetting,
    ClaimCase,
    InsurerQuery,
    InsurerSubmission,
    LetterStatus,
    Position,
    PreAuthLetter,
    SettlementStep,
    SubmissionStatus,
    TraceEvent,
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
        "kind": "approval",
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


# --- Filing --------------------------------------------------------------------------------

LETTER_STATUS = {
    SubmissionStatus.QUERIED: LetterStatus.QUERY_RAISED,
    SubmissionStatus.ACCEPTED: LetterStatus.ACCEPTED,
    SubmissionStatus.DENIED: LetterStatus.REJECTED,
}


def engine_step(state: AgentState, sub: InsurerSubmission) -> SettlementStep:
    adj = next(a for a in chosen_strategy(state).adjudications if a.claim_id == sub.claim_id)
    return next(step for step in adj.steps if step.policy_id == sub.policy_id)


@dataclass
class Outcome:
    """One insurer answer, recorded: the updated submission, plus what it adds to the state."""

    submission: InsurerSubmission
    queries: list[InsurerQuery] = field(default_factory=list)
    issues: list[ValidationIssue] = field(default_factory=list)
    events: list[TraceEvent] = field(default_factory=list)


def record(
    node: str, sub: InsurerSubmission, decision: ClaimDecision, step: SettlementStep
) -> Outcome:
    """Turn the insurer's answer into a status, and check an approval against the engine."""
    label = f"{sub.claim_id} → {sub.policy_id}"
    if decision.status is DecisionStatus.QUERIED:
        query = decision.query.model_copy(update={"query_id": decision.query_id})
        return Outcome(
            sub.model_copy(
                update={"status": SubmissionStatus.QUERIED, "disposition": decision.disposition}
            ),
            queries=[query],
            events=[
                note(
                    TraceEventType.DECISION,
                    f"{label}: insurer asked for {', '.join(query.requested_documents)}",
                    message=query.message,
                )
            ],
        )
    if decision.status is DecisionStatus.DENIED:
        denied = sub.model_copy(
            update={"status": SubmissionStatus.DENIED, "disposition": decision.disposition}
        )
        issue = ValidationIssue(
            node=node,
            check="insurer_denied",
            message=f"{label}: denied: {decision.disposition} {decision.errors}",
            retryable=False,
        )
        return Outcome(denied, issues=[issue])

    paid = decision.adjudication.paid_paise if decision.adjudication else None
    accepted = sub.model_copy(
        update={
            "status": SubmissionStatus.ACCEPTED,
            "insurer_paid_paise": paid,
            "reference": decision.reference,
            "disposition": decision.disposition,
        }
    )
    differences = decision.discrepancies(step)
    events = [
        note(
            TraceEventType.DECISION,
            f"{label}: {decision.disposition}",
            engine=format_inr(sub.expected_paid_paise),
            insurer=format_inr(paid) if paid is not None else None,
            matches_engine=not differences,
            reference=decision.reference,
        )
    ]
    issues = []
    if differences:
        # The engine and the insurer apply the same terms to the same history, so a gap
        # means a fact differs between them; retrying would give the same answer.
        issues.append(
            ValidationIssue(
                node=node,
                check="insurer_disagrees",
                message=f"{label}: the insurer's figures differ from the engine's: "
                + "; ".join(differences),
                retryable=False,
            )
        )
    return Outcome(accepted, issues=issues, events=events)


def _letters(letters: list[PreAuthLetter], subs: list[InsurerSubmission]) -> list[PreAuthLetter]:
    """A pre-auth letter follows its submission once it has been sent."""
    sent = {
        (s.policy_id, s.claim_id): s
        for s in subs
        if s.use == "preauthorization" and s.status in LETTER_STATUS
    }
    out = []
    for letter in letters:
        sub = sent.get((letter.policy_id, letter.claim_id))
        if sub is not None:
            letter = letter.model_copy(
                update={"status": LETTER_STATUS[sub.status], "reference": sub.reference}
            )
        out.append(letter)
    return out


def submit_preauth(state: AgentState, *, insurer: InsurerClient) -> Update:
    """File the approved plan in order, stopping at the first submission that must wait.

    Anything already sent is skipped, so running again after a query (or a retry) never
    files a claim twice. A second payer is sent what the first insurer actually paid.
    """
    cases = {case.claim_id: case for case in state.cases}
    subs = list(state.submissions)
    queries = list(state.queries)
    issues: list[ValidationIssue] = []
    events: list[TraceEvent] = []
    start = len(insurer.calls)
    for i, sub in enumerate(subs):
        if sub.status is SubmissionStatus.ACCEPTED:
            continue
        if sub.status is not SubmissionStatus.APPROVED:
            events.append(
                note(
                    TraceEventType.DECISION,
                    f"holding the rest of the plan: {sub.claim_id} → {sub.policy_id} "
                    f"is {sub.status}",
                )
            )
            break
        prior = None
        if sub.position is Position.SECOND:
            first = next(
                s for s in subs if s.claim_id == sub.claim_id and s.position is Position.FIRST
            )
            prior = first.insurer_paid_paise
        submission = ClaimSubmission(
            case=cases[sub.claim_id],
            policy_id=sub.policy_id,
            payer_sequence=sub.payer_sequence,
            prior_payer_paid_paise=prior,
            attachments=sub.attachments,
        )
        send = insurer.submit_preauth if sub.use == "preauthorization" else insurer.submit_claim
        try:
            decision = send(submission)
        except InsurerError as exc:
            issues.append(exc.to_issue("submit_preauth"))
            break
        outcome = record("submit_preauth", sub, decision, engine_step(state, sub))
        subs[i] = outcome.submission
        queries += outcome.queries
        issues += outcome.issues
        events += outcome.events
        if outcome.submission.status is not SubmissionStatus.ACCEPTED or outcome.issues:
            break
    result = checked(state, "submit_preauth", issues)
    return {
        **result,
        "submissions": subs,
        "letters": _letters(state.letters, subs),
        "queries": queries,
        "trace": calls_since(insurer, start) + events + result.get("trace", []),
    }


def route_after_submit(state: AgentState) -> tuple[str, str]:
    if state.validation_errors:
        final = [i for i in state.validation_errors if not i.retryable]
        if final:
            return "human_review", f"{len(final)} insurer answer(s) a retry cannot change"
        if state.retries.get("submit_preauth", 0) <= MAX_RETRIES:
            return "retry", "the insurer could not be reached; filing again"
        return "human_review", f"filing failed after {MAX_RETRIES} retries"
    open_queries = [q for q in state.queries if not q.answered]
    if open_queries:
        return "query", f"{len(open_queries)} insurer query(ies) to answer"
    waiting = [s for s in state.submissions if s.status is not SubmissionStatus.ACCEPTED]
    if waiting:
        return "done", f"{len(waiting)} submission(s) not accepted; see the trace"
    return "done", "every claim and pre-auth accepted, at the engine's amounts"


# --- Insurer queries -----------------------------------------------------------------------


def handle_query(state: AgentState, *, insurer: InsurerClient) -> Update:
    """Answer each open query with the documents it asks for, when the run holds them.

    The reply goes to the insurer's Communication; its answer is recorded and checked like a
    first answer. A request for a document the run doesn't have, or a query still open after
    everything asked for was sent, goes to a person: sending the same thing again can't help.
    """
    held = {doc.doc_id for doc in state.documents}
    subs = list(state.submissions)
    queries: list[InsurerQuery] = []
    issues: list[ValidationIssue] = []
    events: list[TraceEvent] = []
    start = len(insurer.calls)
    for query in state.queries:
        if query.answered:
            queries.append(query)
            continue
        label = f"{query.claim_id} → {query.policy_id}"
        missing = [d for d in query.requested_documents if d not in held]
        if missing:
            queries.append(query)
            issues.append(
                ValidationIssue(
                    node="handle_query",
                    check="query_needs_documents",
                    message=f"{label}: the insurer asks for {', '.join(missing)}, "
                    "which this run does not have",
                    retryable=False,
                )
            )
            continue
        i = next(
            n
            for n, s in enumerate(subs)
            if (s.policy_id, s.claim_id) == (query.policy_id, query.claim_id)
        )
        sub = subs[i]
        pended = ClaimDecision(
            policy_id=sub.policy_id,
            claim_id=sub.claim_id,
            use=sub.use,
            status=DecisionStatus.QUERIED,
            disposition=sub.disposition,
            query=query,
            query_id=query.query_id,
        )
        try:
            decision = insurer.answer_query(
                pended,
                attachments=query.requested_documents,
                message=f"Attached as requested: {', '.join(query.requested_documents)}.",
            )
        except InsurerError as exc:
            queries.append(query)
            issues.append(exc.to_issue("handle_query"))
            continue
        sent = sub.model_copy(
            update={"attachments": [*sub.attachments, *query.requested_documents]}
        )
        outcome = record("handle_query", sent, decision, engine_step(state, sub))
        subs[i] = outcome.submission
        events += outcome.events
        issues += outcome.issues
        if outcome.submission.status is SubmissionStatus.QUERIED:
            queries += outcome.queries
            issues.append(
                ValidationIssue(
                    node="handle_query",
                    check="query_still_open",
                    message=f"{label}: still open after sending "
                    f"{', '.join(query.requested_documents)}: {decision.disposition}",
                    retryable=False,
                )
            )
        else:
            queries.append(query.model_copy(update={"answered": True}))
    result = checked(state, "handle_query", issues)
    return {
        **result,
        "submissions": subs,
        "letters": _letters(state.letters, subs),
        "queries": queries,
        "trace": calls_since(insurer, start) + events + result.get("trace", []),
    }


def route_after_query(state: AgentState) -> tuple[str, str]:
    """Back to filing once answered; a reply the insurer couldn't receive is sent again."""
    if state.validation_errors:
        final = [i for i in state.validation_errors if not i.retryable]
        if final:
            return "human_review", f"{len(final)} query problem(s) a retry cannot fix"
        if state.retries.get("handle_query", 0) <= MAX_RETRIES:
            return "ask_again", "the reply did not reach the insurer; sending it again"
        return "human_review", f"the reply failed after {MAX_RETRIES} retries"
    return "continue", "query answered; filing the rest of the plan"
