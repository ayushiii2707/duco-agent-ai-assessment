"""Each scenario variant (PLAN §5.2) runs the real graph and must take its own path."""

import pytest

from duco import scenarios
from duco.graph.build import approve_all, hand_over, run_case
from duco.graph.trace import read_trace, verify_chain
from duco.schemas import TraceEventType


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    out = {}
    for name in scenarios.names():
        variant = scenarios.load(name)
        state, trace_path = run_case(
            runs_dir=tmp_path_factory.mktemp(name),
            run_id=name,
            png=False,
            approver=approve_all,
            reviewer_answer=hand_over,
            **scenarios.run_kwargs(variant),
        )
        out[name] = (state, read_trace(trace_path), trace_path)
    return out


def path(trace) -> list[str]:
    return [e.node for e in trace if e.event is TraceEventType.NODE_ENTER]


def route(trace) -> tuple[str, ...]:
    """Nodes entered plus every retry, in order: what the agent did, not what it computed."""
    return tuple(
        e.node if e.event is TraceEventType.NODE_ENTER else f"retry:{e.node}"
        for e in trace
        if e.event in (TraceEventType.NODE_ENTER, TraceEventType.RETRY)
    )


def reasons(trace) -> str:
    return "\n".join(e.reason or "" for e in trace)


def test_every_variant_is_defined():
    assert scenarios.names() == [
        "blurred_invoice",
        "insurer_503",
        "main",
        "naic_comparator",
        "oop_only",
        "room_upgrade",
        "single_policy",
    ]


def test_each_variant_changes_the_route_or_the_settlement(runs):
    # The node path differs for every variant except two whose difference is in the money:
    # room_upgrade routes like the main case and naic_comparator like oop_only, but each
    # settles differently.
    routes = {name: route(trace) for name, (_, trace, _) in runs.items()}
    money_variants = {"room_upgrade": "main", "naic_comparator": "oop_only"}
    graph_variants = [n for n in routes if n not in money_variants]
    assert len({routes[n] for n in graph_variants}) == len(graph_variants)
    for variant, like in money_variants.items():
        assert routes[variant] == routes[like]
    assert plan_b_surgery(runs["room_upgrade"][0]) != plan_b_surgery(runs["main"][0])
    assert {s.total_oop_paise for s in runs["naic_comparator"][0].strategies} != {600000}


def plan_b_surgery(state):
    return next(
        step
        for adj in state.strategies[0].adjudications
        if adj.claim_id == "CLM-SURG-AARAV"
        for step in adj.steps
        if step.policy_id == "PLAN-B"
    )


def test_every_trace_is_an_intact_chain(runs):
    for _, trace, trace_path in runs.values():
        assert trace and verify_chain(trace_path)


def test_main_files_both_policies_and_answers_the_query(runs):
    state, trace, _ = runs["main"]
    assert state.strategies[0].total_oop_paise == 600000
    assert "handle_query" in path(trace)
    assert sorted(state.coverage) == ["PLAN-A", "PLAN-B"]


def test_single_policy_settles_with_plan_a_alone(runs):
    state, trace, _ = runs["single_policy"]
    assert sorted(state.coverage) == ["PLAN-A"]
    assert "PLAN-B is not in force" in reasons(trace)
    assert len(state.strategies) == 1
    # Physio: ₹30,000 - ₹9,000 from PLAN-A; surgery: ₹4,50,000 - ₹4,00,500 cashless.
    assert state.strategies[0].total_oop_paise == 2100000 + 4950000
    assert {s.policy_id for s in state.submissions} == {"PLAN-A"}
    assert "handle_query" not in path(trace)  # only Insurer2 sends the MRI query


def test_blurred_invoice_retries_then_goes_to_a_person(runs):
    state, trace, _ = runs["blurred_invoice"]
    route = path(trace)
    assert route.count("extract") == 3  # first read and two retries
    assert route[-2:] == ["human_review", "final_answer"]
    assert "adjudicate" not in route and not state.submissions
    assert any(i.check == "line_items_sum_to_total" for i in state.validation_errors)


def test_insurer_503_is_retried_and_recovers(runs):
    state, trace, _ = runs["insurer_503"]
    retries = [e for e in trace if e.event is TraceEventType.RETRY]
    assert [(e.node, e.detail["status_code"]) for e in retries] == [("fetch_coverage", 503)]
    assert path(trace).count("fetch_coverage") == 1  # the client's backoff recovered in-node
    assert state.strategies[0].total_oop_paise == 600000
    assert "human_review" not in path(trace)


def test_room_upgrade_makes_plan_b_deduct_proportionately(runs):
    state, _, _ = runs["room_upgrade"]
    surgery = [
        step
        for adj in state.strategies[0].adjudications
        if adj.claim_id == "CLM-SURG-AARAV"
        for step in adj.steps
    ]
    plan_a = next(s for s in surgery if s.policy_id == "PLAN-A")
    plan_b = next(s for s in surgery if s.policy_id == "PLAN-B")
    assert plan_a.room_rent_deduction_paise == 0  # ₹4,500/day is within PLAN-A's ₹5,000 cap
    # PLAN-B caps rooms at ₹3,000/day: (4,500 - 3,000) / 4,500 of ₹4,50,000 = ₹1,50,000.
    assert plan_b.room_rent_deduction_paise == 15000000
    # ₹4,50,000 - ₹1,50,000 = ₹3,00,000 is still above PLAN-B's ₹2,50,000 ACL sub-limit, so
    # the sub-limit binds first and PLAN-B's payable, and the family's total, are unchanged.
    main_b = plan_b_surgery(runs["main"][0])
    assert main_b.room_rent_deduction_paise == 0
    assert plan_b.admissible_paise == main_b.admissible_paise == 25000000
    assert plan_b.limit_key == "arthroscopic_ligament_reconstruction"
    assert state.strategies[0].total_oop_paise == 600000


def test_oop_only_skips_letters_and_filing(runs):
    state, trace, _ = runs["oop_only"]
    route = path(trace)
    assert "draft_letter" not in route and "approval_gate" not in route
    assert not state.letters and not state.submissions
    assert state.strategies[0].total_oop_paise == 600000
    assert "pre-auth letters were not requested" in reasons(trace)


def test_naic_comparator_order_changes_out_of_pocket(runs):
    """Hand-computed (WORKFLOW #35). PLAN-B is a non-duplication secondary: it pays its own
    benefit less what the first plan paid; PLAN-A pays as a standard secondary.

    PT ₹30,000 (A ₹9,000, B wallet ₹15,000):
      A then B: 9,000 + max(0, 15,000 - 9,000) = 15,000 paid → Priya pays ₹15,000
      B then A: 15,000 + min(15,000, 9,000)    = 24,000 paid → Priya pays ₹6,000
    Surgery ₹4,50,000 (A ₹4,00,500, B ₹1,88,000):
      A then B: 4,00,500 + max(0, 1,88,000 - 4,00,500) = 4,00,500 → Aarav pays ₹49,500
      B then A: 1,88,000 + min(2,62,000, 4,00,500)      = 4,50,000 → Aarav pays ₹0
    """
    state, trace, _ = runs["naic_comparator"]
    oop = {s.strategy_id: s.total_oop_paise for s in state.strategies}
    assert oop == {
        "CLM-PT-PRIYA:PLAN-A-first__CLM-SURG-AARAV:PLAN-B-first": 1500000,
        "CLM-PT-PRIYA:PLAN-B-first__CLM-SURG-AARAV:PLAN-B-first": 600000,
        "CLM-PT-PRIYA:PLAN-A-first__CLM-SURG-AARAV:PLAN-A-first": 6450000,
        "CLM-PT-PRIYA:PLAN-B-first__CLM-SURG-AARAV:PLAN-A-first": 5550000,
    }
    # NAIC §6D(1) fixes the order (each person's own employer plan first), so it ranks first.
    top = state.strategies[0]
    assert top.strategy_id == "CLM-PT-PRIYA:PLAN-A-first__CLM-SURG-AARAV:PLAN-B-first"
    assert all(o.framework == "naic_comparator" for o in top.orderings)
    assert all("US comparator" in o.label for o in top.orderings)
    rec = state.recommendation
    assert rec.headline.startswith("US comparator (not Indian law)")
    assert "₹6,000 to ₹64,500" in " ".join(rec.reasons)
    assert any("never applied to spouses" in a for a in rec.assumptions)
    assert "NAIC §6D(1) puts PLAN-B first" in reasons(trace)
    assert not state.letters and not state.submissions  # a comparison: nothing is filed


def test_the_irdai_goldens_do_not_move_under_the_comparator_variant(runs):
    state, _, _ = runs["main"]
    assert {s.total_oop_paise for s in state.strategies} == {600000}
    assert all(o.framework == "irdai" for s in state.strategies for o in s.orderings)
