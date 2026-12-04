"""An insurer's query is answered with the documents it asks for, then filing carries on."""

import pytest

from duco.graph.build import approve_all, run_case, start_run
from duco.graph.nodes import submit
from duco.graph.nodes.routing import MAX_RETRIES
from duco.graph.trace import read_trace
from duco.insurers.client import InsurerClient, InsurerTimeout
from duco.insurers.faults import Operation
from duco.schemas import AgentState, LetterStatus, SubmissionStatus, TraceEventType
from tests.unit.test_graph_submit import approved, file


@pytest.fixture(scope="module")
def main_run(tmp_path_factory):
    return run_case(runs_dir=tmp_path_factory.mktemp("runs"), png=False, approver=approve_all)


def test_the_mri_query_is_answered_and_every_figure_matches(main_run):
    state, trace_path = main_run
    [query] = state.queries
    assert query.answered and query.requested_documents == ["mri_report"]
    surgery_b = state.submissions[-1]
    assert surgery_b.status is SubmissionStatus.ACCEPTED
    assert surgery_b.attachments == ["surgeon_estimate", "mri_report"]
    assert surgery_b.insurer_paid_paise == surgery_b.expected_paid_paise == 4950000
    assert all(x.status is LetterStatus.ACCEPTED and x.reference for x in state.letters)

    events = read_trace(trace_path)
    asked = next(e for e in events if "insurer asked for mri_report" in (e.reason or ""))
    replied = next(e for e in events if e.reason == "insurer PLAN-B communication attempt 1: ok")
    settled = next(e for e in events if e.node == "handle_query" and "matches_engine" in e.detail)
    assert asked.seq < replied.seq < settled.seq
    assert settled.detail["matches_engine"] and settled.detail["insurer"] == "₹49,500"
    routed = [e.reason for e in events if e.node == "handle_query" and "next" in e.detail]
    assert routed == ["query answered; filing the rest of the plan"]


@pytest.fixture(scope="module")
def queried(tmp_path_factory) -> tuple[AgentState, InsurerClient]:
    state = start_run(runs_dir=tmp_path_factory.mktemp("runs"), png=False).state
    insurer = InsurerClient.in_process("main")
    return file(approved(state), insurer), insurer


def answer(state: AgentState, insurer) -> AgentState:
    update = submit.handle_query(state, insurer=insurer)
    retries = {**state.retries, **update.pop("retries", {})}
    return state.model_copy(update={**update, "retries": retries, "trace": []})


def test_a_document_the_run_does_not_hold_goes_to_a_person(queried):
    state, insurer = queried
    without_mri = [d for d in state.documents if d.doc_id != "mri_report"]
    before = len(insurer.calls)
    after = answer(state.model_copy(update={"documents": without_mri}), insurer)
    assert len(insurer.calls) == before
    [issue] = after.validation_errors
    assert issue.check == "query_needs_documents" and "mri_report" in issue.message
    assert submit.route_after_query(after)[0] == "human_review"


class Replies:
    """Wraps the real client, but answers queries with a fixed outcome."""

    def __init__(self, insurer, outcome):
        self.insurer, self.outcome, self.calls = insurer, outcome, insurer.calls

    def answer_query(self, decision, **kwargs):
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return decision.model_copy(update={"disposition": self.outcome})


def test_a_query_still_open_after_sending_everything_goes_to_a_person(queried):
    state, insurer = queried
    after = answer(state, Replies(insurer, "Query still open: please call us"))
    assert after.submissions[-1].status is SubmissionStatus.QUERIED
    assert [i.check for i in after.validation_errors] == ["query_still_open"]
    assert not after.queries[0].answered
    assert submit.route_after_query(after)[0] == "human_review"


def test_a_reply_that_does_not_arrive_is_sent_again_then_goes_to_a_person(queried):
    state, insurer = queried
    timeout = InsurerTimeout("timed out", policy_id="PLAN-B", operation=Operation.COMMUNICATION)
    for attempt in range(1, MAX_RETRIES + 2):
        state = answer(state, Replies(insurer, timeout))
        expected = "ask_again" if attempt <= MAX_RETRIES else "human_review"
        assert submit.route_after_query(state)[0] == expected


def test_an_answered_query_is_not_answered_twice(queried):
    state, insurer = queried
    done = answer(state, insurer)
    assert done.queries[0].answered and done.validation_errors == []
    before = len(insurer.calls)
    again = answer(done, insurer)
    assert len(insurer.calls) == before and again.submissions == done.submissions


def test_the_trace_shows_the_pause_the_query_and_the_resume(main_run):
    _, trace_path = main_run
    kinds = [e.event for e in read_trace(trace_path)]
    for event in (TraceEventType.INTERRUPT, TraceEventType.RESUME):
        assert event in kinds
    assert kinds.index(TraceEventType.INTERRUPT) < kinds.index(TraceEventType.RESUME)
