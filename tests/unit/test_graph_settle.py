"""The graph settles the case on the real engine, with coverage from the mock insurers."""

import pytest

from duco.graph.build import hand_over, run_case
from duco.graph.nodes import routing, settle
from duco.graph.trace import read_trace
from duco.schemas import AgentState, Person, TraceEventType, ValidationIssue
from tests.conftest import load_fixture
from tests.golden import expected as gx


def _path(trace_path):
    return [e.node for e in read_trace(trace_path) if e.event is TraceEventType.NODE_ENTER]


def _signature(strategy: dict) -> tuple:
    """A strategy without its id: payer order and amounts per claim, totals, rank."""
    claims = sorted(
        (
            a["claim_id"],
            tuple(s["policy_id"] for s in a["steps"]),
            a["member_oop_paise"],
            a["upfront_cash_paise"],
        )
        for a in strategy["adjudications"]
    )
    totals = (strategy["total_oop_paise"], strategy["upfront_cash_paise"], strategy["rank"])
    return (*claims, totals, tuple(sorted(strategy["remaining_si_paise"].items())))


@pytest.fixture(scope="module")
def main_run(tmp_path_factory):
    return run_case(run_id="settle-main", runs_dir=tmp_path_factory.mktemp("runs"), png=False)


def test_recommendation_matches_the_golden_numbers(main_run):
    state, _ = main_run
    best = state.strategies[0]
    assert state.recommendation.strategy_id == best.strategy_id
    assert best.upfront_cash_paise == 79_500_00
    assert best.total_oop_paise == 6_000_00
    assert best.remaining_si_paise[gx.PLAN_A] == 90_500_00
    for adj in best.adjudications:
        assert adj.steps[0].policy_id == gx.PLAN_A


def test_engine_strategies_match_the_fixture_strategies(main_run):
    state, _ = main_run
    fixture = load_fixture("strategies.json")["strategies"]
    engine = [s.model_dump(mode="json") for s in state.strategies]
    assert sorted(map(_signature, engine)) == sorted(map(_signature, fixture))


def test_insurer_calls_and_the_decision_are_traced(main_run):
    _, trace_path = main_run
    events = read_trace(trace_path)
    calls = [e.reason for e in events if e.node == "fetch_coverage"]
    assert "insurer PLAN-A eligibility attempt 1: ok" in calls
    assert "insurer PLAN-B network attempt 1: ok" in calls
    [decision] = [
        e for e in events if e.node == "adjudicate" and e.event is TraceEventType.DECISION
    ]
    assert "₹79,500" in decision.reason and "₹6,000" in decision.reason
    assert any(e.node == "validate_math" and "invariants hold" in (e.reason or "") for e in events)


@pytest.mark.parametrize("scenario", ["insurer_503", "stale_accumulators", "rate_limited"])
def test_a_transient_insurer_fault_is_retried_and_the_run_goes_on(scenario, tmp_path):
    state, trace_path = run_case(run_id=scenario, runs_dir=tmp_path, scenario=scenario, png=False)
    retries = [
        e
        for e in read_trace(trace_path)
        if e.node == "fetch_coverage" and e.event is TraceEventType.RETRY
    ]
    assert retries
    assert "plan_orderings" in _path(trace_path)
    assert state.strategies[0].total_oop_paise == 6_000_00


def test_an_insurer_outage_goes_to_human_review(tmp_path):
    state, trace_path = run_case(
        run_id="outage",
        runs_dir=tmp_path,
        scenario="insurer_outage",
        png=False,
        reviewer_answer=hand_over,
    )
    path = _path(trace_path)
    # human_review is entered twice: once to pause, once on resume.
    assert path[-4:] == ["fetch_coverage", "human_review", "human_review", "final_answer"]
    assert "plan_orderings" not in path
    [issue] = state.validation_errors
    assert issue.check == "insurer_unavailable" and not issue.retryable
    routed = [
        e
        for e in read_trace(trace_path)
        if e.node == "fetch_coverage" and e.event is TraceEventType.DECISION
    ]
    assert routed[-1].detail["next"] == "human_review"


def _settled_state(main_run) -> AgentState:
    state, _ = main_run
    return state.model_copy(update={"validation_errors": [], "retries": {}})


def test_plan_orderings_offers_every_legal_order(main_run):
    update = settle.plan_orderings(_settled_state(main_run))
    by_claim = {}
    for o in update["candidate_orderings"]:
        by_claim.setdefault(o.claim_id, []).append(o.sequence)
    assert by_claim == {
        gx.PT_CLAIM: [[gx.PLAN_A, gx.PLAN_B], [gx.PLAN_B, gx.PLAN_A]],
        gx.SURGERY_CLAIM: [[gx.PLAN_A, gx.PLAN_B], [gx.PLAN_B, gx.PLAN_A]],
    }


def test_broken_math_is_not_retried(main_run):
    state = _settled_state(main_run)
    broken = state.strategies[0].model_copy(deep=True)
    broken.adjudications[0].member_oop_paise += 1
    update = settle.validate_math(state.model_copy(update={"strategies": [broken]}))
    assert update["validation_errors"]
    assert all(not i.retryable for i in update["validation_errors"])
    after = state.model_copy(update={"validation_errors": update["validation_errors"]})
    assert routing.route_after_check("adjudicate")(after)[0] == "human_review"


def test_a_patient_no_policy_covers_is_escalated(main_run):
    state = _settled_state(main_run)
    stranger = Person(person_id="P-UNKNOWN", full_name="Nobody Covered")
    case = state.cases[0].model_copy(update={"patient_id": stranger.person_id})
    update = settle.adjudicate(state.model_copy(update={"cases": [case]}))
    [issue] = update["validation_errors"]
    assert issue.check == "no_covering_policy" and not issue.retryable
    checked = settle.validate_math(state.model_copy(update=update))
    assert checked["validation_errors"] == [issue]


def test_router_escalates_an_issue_a_retry_cannot_fix():
    state = AgentState(
        run_id="r",
        validation_errors=[ValidationIssue(node="n", check="c", message="m", retryable=False)],
    )
    choice, reason = routing.route_after_check("extract")(state)
    assert choice == "human_review" and "cannot fix" in reason
