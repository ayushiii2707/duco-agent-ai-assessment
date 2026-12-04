"""Nothing goes to an insurer until a person approves the filing plan at the gate."""

import pytest
from pydantic import BaseModel

from duco.graph.build import approve_all, hand_over, new_checkpointer, run_case, start_run
from duco.graph.nodes import submit
from duco.graph.nodes.routing import MAX_RETRIES
from duco.graph.trace import read_trace, verify_chain
from duco.insurers.client import InsurerClient
from duco.insurers.faults import Operation
from duco.schemas import LetterStatus, SubmissionStatus, TraceEventType

SENDS = {Operation.PREAUTH, Operation.CLAIM, Operation.COMMUNICATION}


def _sent(insurer: InsurerClient) -> list:
    return [c for c in insurer.calls if c.operation in SENDS]


@pytest.fixture
def paused(tmp_path):
    insurer = InsurerClient.in_process("main")
    return start_run(runs_dir=tmp_path, png=False, insurer=insurer), insurer


def test_the_run_pauses_at_the_gate_with_nothing_sent(paused):
    run, insurer = paused
    [request] = run.pending
    assert _sent(insurer) == []
    state = run.state
    assert all(letter.status is LetterStatus.DRAFT for letter in state.letters)
    assert [e.event for e in read_trace(run.trace_path)][-1] is TraceEventType.INTERRUPT
    assert request["question"].startswith("Send these claims")


def test_the_plan_files_in_date_order_with_the_engine_amounts(paused):
    run, _ = paused
    [request] = run.pending
    plan = [
        (s["claim_id"], s["policy_id"], s["use"], s["position"], s["expected_paid"])
        for s in request["submissions"]
    ]
    # Priya's physio claim first: it meets part of the family deductible Aarav's surgery
    # is settled against, and an insurer only counts it once the claim has reached it.
    assert plan == [
        ("CLM-PT-PRIYA", "PLAN-A", "claim", "first", "₹9,000"),
        ("CLM-PT-PRIYA", "PLAN-B", "claim", "second", "₹15,000"),
        ("CLM-SURG-AARAV", "PLAN-A", "preauthorization", "first", "₹4,00,500"),
        ("CLM-SURG-AARAV", "PLAN-B", "preauthorization", "second", "₹49,500"),
    ]
    assert [s["attachments"] for s in request["submissions"]][::2] == [
        ["pt_invoice"],
        ["surgeon_estimate"],
    ]
    # Offline there is no saved clinical review, so the person is told it is still open.
    assert {tuple(x["open_items"]) for x in request["letters"]} == {("clinical_review",)}


def test_without_an_approver_run_case_stops_at_the_gate(tmp_path):
    state, trace_path = run_case(runs_dir=tmp_path, png=False)
    assert state.submissions == [] and state.approval is None
    assert "render_outputs" not in {e.node for e in read_trace(trace_path)}


def test_approval_resumes_the_run_and_marks_everything_approved(paused):
    run, _ = paused
    run.resume({"approved": True, "approver": "Priya Sen", "note": "go ahead"})
    assert run.pending == []
    state = run.state
    assert state.approval.approver == "Priya Sen"
    assert len(state.submissions) == 4
    events = read_trace(run.trace_path)
    resumed = next(e for e in events if e.event is TraceEventType.RESUME)
    assert resumed.reason == "Priya Sen approved sending 4 submission(s)"
    assert resumed.detail["note"] == "go ahead"
    assert verify_chain(run.trace_path)


def test_a_declined_plan_sends_nothing_and_still_delivers_the_outputs(paused):
    run, insurer = paused
    run.resume({"approved": False, "approver": "Priya Sen"})
    state = run.state
    assert _sent(insurer) == []
    assert all(s.status is SubmissionStatus.PLANNED for s in state.submissions)
    assert all(letter.status is LetterStatus.DRAFT for letter in state.letters)
    nodes = [e.node for e in read_trace(run.trace_path) if e.event is TraceEventType.NODE_ENTER]
    assert "submit_preauth" not in nodes and nodes[-2:] == ["render_outputs", "final_answer"]
    assert state.outputs


def test_an_unreadable_answer_is_asked_again_then_goes_to_a_person(paused):
    run, insurer = paused
    run.resume("yes please")
    [again] = run.pending
    assert (
        again["question"]
        == "Send these claims and pre-authorizations to the insurers, in this order?"
    )
    assert run.state.retries["approval_gate"] == 1
    for _ in range(MAX_RETRIES):
        run.resume({"approve": True})
    [review] = run.pending
    assert review["kind"] == "human_review" and review["escalated_from"] == "approval_gate"
    run.resume(hand_over(review))
    assert run.pending == []
    nodes = [e.node for e in read_trace(run.trace_path) if e.event is TraceEventType.NODE_ENTER]
    # Each ask enters the gate twice: once to pause, once on resume.
    assert nodes.count("approval_gate") == 2 * (MAX_RETRIES + 1)
    assert "human_review" in nodes and _sent(insurer) == []


def test_an_approver_answers_for_the_person(tmp_path):
    state, trace_path = run_case(runs_dir=tmp_path, png=False, approver=approve_all)
    assert state.approval.approved
    assert "auto-approve (--approve) approved" in " ".join(
        e.reason or "" for e in read_trace(trace_path)
    )


def test_no_admission_means_no_filing_plan(paused):
    run, _ = paused
    state = run.state
    outpatient = [c for c in state.cases if c.planned_date is None]
    assert submit.plan_submissions(state.model_copy(update={"cases": outpatient})) == []


def test_claims_after_the_admission_are_not_filed_yet(paused):
    run, _ = paused
    state = run.state
    later = [
        c.model_copy(update={"service_dates": [d.replace(year=2027) for d in c.service_dates]})
        if c.planned_date is None
        else c
        for c in state.cases
    ]
    plan = submit.plan_submissions(state.model_copy(update={"cases": later}))
    assert {s.claim_id for s in plan} == {"CLM-SURG-AARAV"}


class Stranger(BaseModel):
    name: str = "x"


def test_checkpoints_restore_our_state_and_nothing_else(paused):
    run, _ = paused
    serde = new_checkpointer().serde
    state = run.state
    assert serde.loads_typed(serde.dumps_typed(state)) == state
    assert not isinstance(serde.loads_typed(serde.dumps_typed(Stranger())), Stranger)
