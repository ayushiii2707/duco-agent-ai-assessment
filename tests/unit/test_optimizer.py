"""Ordering enumeration and ranking (cob-india skill: OOP, upfront, sum insured, convention)."""

import pytest

from duco.cob.optimizer import optimize
from duco.cob.orderings import irdai_orderings
from duco.compliance import regulations
from duco.schemas import Framework
from tests.golden import expected as gx

A, B = gx.PLAN_A, gx.PLAN_B


def _case(cases, claim_id):
    return next(c for c in cases if c.claim_id == claim_id)


def test_every_permutation_of_the_patients_policies_is_legal(cases, schedules):
    orderings = irdai_orderings(_case(cases, gx.SURGERY_CLAIM), schedules)
    assert sorted(o.sequence for o in orderings) == [[A, B], [B, A]]
    assert {o.framework for o in orderings} == {Framework.IRDAI}


def test_labels_say_why_an_ordering_is_attractive(cases, schedules):
    labels = {
        o.sequence[0]: o.label for o in irdai_orderings(_case(cases, gx.SURGERY_CLAIM), schedules)
    }
    assert "cashless" in labels[A]
    assert "own policy" in labels[B]


def test_a_patient_on_one_policy_has_one_ordering(cases, schedules):
    only_a = {A: schedules[A]}
    (ordering,) = irdai_orderings(_case(cases, gx.SURGERY_CLAIM), only_a)
    assert ordering.sequence == [A]


def test_a_patient_no_policy_covers_has_no_ordering(cases, schedules):
    stranger = _case(cases, gx.SURGERY_CLAIM).model_copy(update={"patient_id": "P-UNKNOWN"})
    assert irdai_orderings(stranger, schedules) == []


def test_optimize_refuses_a_claim_no_policy_covers(cases, schedules):
    stranger = _case(cases, gx.SURGERY_CLAIM).model_copy(update={"patient_id": "P-UNKNOWN"})
    with pytest.raises(ValueError, match="no policy that covers"):
        optimize([stranger], schedules)


def test_four_strategies_ranked_like_the_fixture(cases, schedules, strategies):
    ranked, _ = optimize(cases, schedules)
    expected = {
        tuple(o.sequence[0] for o in s.orderings): s.rank for s in strategies
    }  # (pt first, surgery first) -> rank
    assert {tuple(o.sequence[0] for o in s.orderings): s.rank for s in ranked} == expected
    assert [s.rank for s in ranked] == [1, 2, 3, 4]


def test_rank_reasons_explain_the_tie_and_the_cash_difference(cases, schedules):
    ranked, _ = optimize(cases, schedules)
    top = ranked[0]
    joined = " ".join(top.rank_reasons)
    assert "₹6,000" in joined and "every ordering" in joined
    assert "₹49,500" in joined and "cashless" in joined


def test_the_tie_reason_quotes_irdai_only_from_the_recorded_clause(cases, schedules):
    # Regulatory text in outputs must come from duco/compliance/regulations.md.
    _, recommendation = optimize(cases, schedules)
    (tie,) = [r for r in recommendation.reasons if "every ordering" in r]
    assert regulations.cited_ids(tie) == ["HI-18a"]
    assert regulations.uncited_quotes(tie) == []
    assert regulations.forbidden_citations(tie) == []


def test_recommendation_states_the_tradeoff_and_assumptions(cases, schedules):
    ranked, recommendation = optimize(cases, schedules)
    assert recommendation.strategy_id == ranked[0].strategy_id
    assert "₹6,000" in recommendation.headline
    assert any("₹90,500" in t and "₹2,29,000" in t for t in recommendation.tradeoffs)
    assert any("assum" in a.lower() for a in recommendation.assumptions)


def test_one_policy_only_still_optimizes(cases, schedules):
    ranked, recommendation = optimize(cases, {A: schedules[A]})
    assert len(ranked) == 1 and ranked[0].rank == 1
    assert recommendation.strategy_id == ranked[0].strategy_id
