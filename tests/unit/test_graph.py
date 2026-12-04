"""The graph runs end to end, traces everything, and routes on state."""

import pytest

from duco.graph.build import approve_all, run_case
from duco.graph.nodes import read, stubs
from duco.graph.trace import read_trace, verify_chain
from duco.insurers import load_plan_schedules, load_providers
from duco.schemas import (
    AgentState,
    Intent,
    LetterStatus,
    TaskPlan,
    TraceEventType,
    ValidationIssue,
)

FULL_PATH = [
    "intake_router",
    "extract",
    "verify_extraction",
    "clinical_code",
    "verify_codes",
    "fetch_coverage",
    "plan_orderings",
    "adjudicate",
    "validate_math",
    "needs_preauth",
    "draft_letter",
    "critique_letter",
    "approval_gate",  # pauses for a person
    "approval_gate",  # runs again on resume
    "submit_preauth",
    "handle_query",  # Insurer2 asks for the MRI before registering the intimation
    "submit_preauth",
    "render_outputs",
    "final_answer",
]


def _path(trace_path):
    return [e.node for e in read_trace(trace_path) if e.event is TraceEventType.NODE_ENTER]


@pytest.fixture(scope="module")
def full_run(tmp_path_factory):
    return run_case(
        run_id="test-full",
        runs_dir=tmp_path_factory.mktemp("runs"),
        png=False,
        approver=approve_all,
    )


def test_full_case_visits_every_stage(full_run):
    state, trace_path = full_run
    assert _path(trace_path) == FULL_PATH
    assert len(state.strategies) == 4
    assert state.recommendation is not None
    assert {letter.policy_id for letter in state.letters} == {"PLAN-A", "PLAN-B"}
    statuses = {letter.policy_id: letter.status for letter in state.letters}
    assert statuses == {"PLAN-A": LetterStatus.ACCEPTED, "PLAN-B": LetterStatus.QUERY_RAISED}


def test_trace_file_is_chained_and_mirrors_node_events(full_run):
    state, trace_path = full_run
    assert trace_path.name == "trace.jsonl" and trace_path.parent.name == "test-full"
    assert verify_chain(trace_path)
    file_hashes = {e.hash for e in read_trace(trace_path)}
    assert {e.hash for e in state.trace} <= file_hashes


def test_routing_decisions_are_traced_with_reasons(full_run):
    _, trace_path = full_run
    decisions = [
        e
        for e in read_trace(trace_path)
        if e.event is TraceEventType.DECISION and "next" in e.detail
    ]
    assert {e.node for e in decisions} >= {"verify_extraction", "needs_preauth", "submit_preauth"}
    assert all(e.reason for e in decisions)


def test_oop_only_query_skips_the_letter_branch(tmp_path):
    plan = TaskPlan(intents=[Intent.OUT_OF_POCKET])
    state, trace_path = run_case(task_plan=plan, runs_dir=tmp_path, png=False)
    path = _path(trace_path)
    assert "draft_letter" not in path and "render_outputs" in path
    assert state.letters == []


def _failing(retries):
    issue = ValidationIssue(node="verify_extraction", check="sum", message="mismatch")
    return AgentState(run_id="r", validation_errors=[issue], retries=retries)


@pytest.mark.parametrize(
    ("retries", "expected"),
    [
        ({}, "retry"),
        ({"extract": 1}, "retry"),
        ({"extract": 2}, "retry"),
        ({"extract": 3}, "human_review"),
    ],
)
def test_failed_check_retries_then_escalates(retries, expected):
    choice, reason = stubs.route_after_check("extract")(_failing(retries))
    assert choice == expected and reason


def test_passing_check_moves_on():
    assert stubs.route_after_check("extract")(AgentState(run_id="r"))[0] == "pass"


def test_verify_node_counts_attempts_and_traces_the_retry(full_run):
    state, _ = full_run
    invoice = state.extractions["pt_invoice"]
    total = invoice.stated_total_paise.model_copy(update={"value": 1})
    broken = {
        **state.extractions,
        "pt_invoice": invoice.model_copy(update={"stated_total_paise": total}),
    }
    update = read.verify_extraction(
        state.model_copy(update={"extractions": broken, "validation_errors": []}),
        schedules=load_plan_schedules(),
        providers=load_providers(),
    )
    assert update["retries"] == {"extract": 1}
    assert update["trace"][-1].event is TraceEventType.RETRY
    assert update["validation_errors"][0].message.startswith("pt_invoice:")
