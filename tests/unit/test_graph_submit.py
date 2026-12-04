"""The approved plan is filed in date order; every insurer answer is checked against the engine."""

import pytest

from duco.graph.build import start_run
from duco.graph.nodes import submit
from duco.graph.nodes.routing import MAX_RETRIES
from duco.insurers.client import (
    ClaimDecision,
    DecisionStatus,
    InsurerClient,
    InsurerUnavailable,
)
from duco.insurers.faults import Operation
from duco.schemas import AgentState, LetterStatus, SubmissionStatus

SENDS = {Operation.PREAUTH, Operation.CLAIM, Operation.COMMUNICATION}


@pytest.fixture(scope="module")
def at_gate(tmp_path_factory) -> AgentState:
    run = start_run(runs_dir=tmp_path_factory.mktemp("runs"), png=False)
    return run.state


def approved(state: AgentState) -> AgentState:
    plan = [
        s.model_copy(update={"status": SubmissionStatus.APPROVED})
        for s in submit.plan_submissions(state)
    ]
    letters = [x.model_copy(update={"status": LetterStatus.APPROVED}) for x in state.letters]
    return state.model_copy(update={"submissions": plan, "letters": letters})


def file(state: AgentState, insurer) -> AgentState:
    update = submit.submit_preauth(state, insurer=insurer)
    retries = {**state.retries, **update.pop("retries", {})}
    return state.model_copy(update={**update, "retries": retries, "trace": []})


def _sent(insurer: InsurerClient) -> list[tuple[str, str]]:
    return [(c.operation, c.policy_id) for c in insurer.calls if c.operation in SENDS]


def test_everything_is_accepted_at_the_engines_amounts(at_gate):
    insurer = InsurerClient.in_process("happy_path")
    state = file(approved(at_gate), insurer)
    assert _sent(insurer) == [
        (Operation.CLAIM, "PLAN-A"),
        (Operation.CLAIM, "PLAN-B"),
        (Operation.PREAUTH, "PLAN-A"),
        (Operation.PREAUTH, "PLAN-B"),
    ]
    assert [(s.status, s.insurer_paid_paise) for s in state.submissions] == [
        (SubmissionStatus.ACCEPTED, s.expected_paid_paise) for s in state.submissions
    ]
    # The second insurer was told what the first paid, and settled the balance from it.
    assert [s.insurer_paid_paise for s in state.submissions] == [
        900000,
        1500000,
        40050000,
        4950000,
    ]
    assert {x.policy_id: x.status for x in state.letters} == {
        "PLAN-A": LetterStatus.ACCEPTED,
        "PLAN-B": LetterStatus.ACCEPTED,
    }
    assert all(x.reference for x in state.letters)
    assert submit.route_after_submit(state) == (
        "done",
        "every claim and pre-auth accepted, at the engine's amounts",
    )


def test_a_query_holds_the_rest_and_is_recorded_for_an_answer(at_gate):
    insurer = InsurerClient.in_process("main")
    state = file(approved(at_gate), insurer)
    assert [s.status for s in state.submissions] == [
        SubmissionStatus.ACCEPTED,
        SubmissionStatus.ACCEPTED,
        SubmissionStatus.ACCEPTED,
        SubmissionStatus.QUERIED,
    ]
    [query] = state.queries
    assert query.policy_id == "PLAN-B" and query.requested_documents == ["mri_report"]
    assert query.query_id and not query.answered
    assert {x.policy_id: x.status for x in state.letters}["PLAN-B"] is LetterStatus.QUERY_RAISED
    assert submit.route_after_submit(state)[0] == "query"


def test_filing_again_sends_nothing_already_accepted(at_gate):
    insurer = InsurerClient.in_process("happy_path")
    state = file(approved(at_gate), insurer)
    before = len(insurer.calls)
    again = file(state, insurer)
    assert len(insurer.calls) == before
    assert again.submissions == state.submissions


def test_skipping_the_earlier_claim_makes_the_insurer_disagree(at_gate):
    # Mark the physio claims as done without sending them: Plan A then applies the whole
    # family deductible to the surgery, and the gap goes to a person.
    state = approved(at_gate)
    skipped = [
        s.model_copy(update={"status": SubmissionStatus.ACCEPTED}) if s.use == "claim" else s
        for s in state.submissions
    ]
    insurer = InsurerClient.in_process("happy_path")
    state = file(state.model_copy(update={"submissions": skipped}), insurer)
    [issue] = state.validation_errors
    assert issue.check == "insurer_disagrees" and not issue.retryable
    assert "deductible_applied_paise: insurer 1000000 paise, engine 500000 paise" in issue.message
    assert _sent(insurer) == [(Operation.PREAUTH, "PLAN-A")]  # Plan B is not sent a wrong prior
    assert submit.route_after_submit(state)[0] == "human_review"


class FakeInsurer:
    """Stands in for the client: answers with a fixed decision or raises."""

    def __init__(self, answer):
        self.answer, self.calls = answer, []

    def _send(self, submission):
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer.model_copy(update={"policy_id": submission.policy_id})

    submit_claim = submit_preauth = _send


def test_a_denial_goes_to_a_person(at_gate):
    denial = ClaimDecision(
        policy_id="",
        claim_id="CLM-PT-PRIYA",
        use="claim",
        status=DecisionStatus.DENIED,
        disposition="Not covered",
        errors=["not-covered"],
    )
    state = file(approved(at_gate), FakeInsurer(denial))
    assert state.submissions[0].status is SubmissionStatus.DENIED
    assert [i.check for i in state.validation_errors] == ["insurer_denied"]
    assert submit.route_after_submit(state)[0] == "human_review"


def test_an_unreachable_insurer_is_retried_then_goes_to_a_person(at_gate):
    insurer = FakeInsurer(InsurerUnavailable("503", policy_id="PLAN-A", operation=Operation.CLAIM))
    state = approved(at_gate)
    for attempt in range(1, MAX_RETRIES + 2):
        state = file(state, insurer)
        assert state.retries["submit_preauth"] == attempt
        expected = "retry" if attempt <= MAX_RETRIES else "human_review"
        assert submit.route_after_submit(state)[0] == expected
    assert all(s.status is SubmissionStatus.APPROVED for s in state.submissions)
