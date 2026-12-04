"""The fixtures stand in for upstream modules, so they must match PLAN §4 and the invariants."""

from itertools import pairwise

import pytest

from duco.config import REPO_ROOT
from duco.perception.pdf import pdf_pages
from duco.perception.reconcile import find_page
from tests.golden import expected as gx
from tests.unit.letter_state import mri_extraction


def _adjudication(strategy, claim_id):
    return next(a for a in strategy.adjudications if a.claim_id == claim_id)


def _step(adjudication, policy_id):
    return next(s for s in adjudication.steps if s.policy_id == policy_id)


def test_cases_match_the_documents(cases):
    pt, surgery = cases
    assert (pt.claim_id, surgery.claim_id) == (gx.PT_CLAIM, gx.SURGERY_CLAIM)
    assert pt.total_paise == pt.line_items_total_paise == gx.PT_BILLED
    assert surgery.total_paise == surgery.line_items_total_paise == gx.SURGERY_BILLED
    assert [li.cpt for li in surgery.line_items] == ["29888", "29881"]
    assert [li.amount_paise for li in surgery.line_items] == [gx.rs(3_50_000), gx.rs(1_00_000)]
    assert pt.processing_date < surgery.processing_date


def test_providers_match_plan_networks(cases, schedules):
    for case in cases:
        for policy_id, schedule in schedules.items():
            in_network = case.provider.provider_id in schedule.network_provider_ids
            assert (case.provider.network_status[policy_id] == "in_network") is in_network


def test_every_ordering_combination_is_present(strategies):
    combos = {tuple(o.sequence[0] for o in s.orderings) for s in strategies}
    assert combos == {(a, b) for a in (gx.PLAN_A, gx.PLAN_B) for b in (gx.PLAN_A, gx.PLAN_B)}


def test_adjudications_hold_the_invariants(strategies):
    for strategy in strategies:
        for adj in strategy.adjudications:
            first, second = adj.steps
            assert sum(s.paid_paise for s in adj.steps) + adj.member_oop_paise == adj.billed_paise
            assert first.paid_paise == first.independent_payable_paise
            assert second.balance_before_paise == adj.billed_paise - first.paid_paise
            assert second.paid_paise == min(
                second.balance_before_paise, second.independent_payable_paise
            )
            assert adj.ordering.sequence == [first.policy_id, second.policy_id]


def test_accumulators_never_decrease(strategies):
    for strategy in strategies:
        for before, after in pairwise(strategy.adjudications):
            for policy_id, acc in after.accumulators_after.items():
                prev = before.accumulators_after[policy_id]
                assert acc.sum_insured_used_paise >= prev.sum_insured_used_paise
                assert acc.family_deductible_met_paise >= prev.family_deductible_met_paise
                for key, used in prev.benefit_used_paise.items():
                    assert acc.benefit_used_paise[key] >= used


@pytest.mark.parametrize("first", [gx.PLAN_A, gx.PLAN_B])
def test_pt_numbers_match_plan(strategies, first):
    strategy = next(s for s in strategies if s.orderings[0].sequence[0] == first)
    pt = _adjudication(strategy, gx.PT_CLAIM)
    a, b = _step(pt, gx.PLAN_A), _step(pt, gx.PLAN_B)
    assert (a.admissible_paise, a.deductible_applied_paise) == (
        gx.PT_A_ADMISSIBLE,
        gx.PT_A_DEDUCTIBLE,
    )
    assert (a.independent_payable_paise, b.independent_payable_paise) == (
        gx.PT_A_PAYABLE,
        gx.PT_B_PAYABLE,
    )
    assert (pt.total_paid_paise, pt.member_oop_paise) == (gx.PT_INSURERS_PAY, gx.PT_PRIYA_OOP)
    assert a.filing_deadline == b.filing_deadline == gx.PT_FILING_DEADLINE


@pytest.mark.parametrize("first", [gx.PLAN_A, gx.PLAN_B])
def test_surgery_numbers_match_plan(strategies, first):
    row = gx.SURGERY_ORDERINGS[first]
    for strategy in (s for s in strategies if s.orderings[1].sequence[0] == first):
        surgery = _adjudication(strategy, gx.SURGERY_CLAIM)
        first_step, second_step = surgery.steps
        assert (first_step.paid_paise, second_step.paid_paise) == (
            row.first_pays,
            row.second_pays,
        )
        assert surgery.member_oop_paise == row.aarav_oop
        assert surgery.upfront_cash_paise == row.paid_at_discharge
        assert strategy.remaining_si_paise == row.remaining_si
        assert strategy.total_oop_paise == gx.FAMILY_OOP


def test_recommendation_is_the_top_ranked_strategy(strategies, recommendation):
    top = min(strategies, key=lambda s: s.rank)
    assert recommendation.strategy_id == top.strategy_id
    assert {o.claim_id: o.sequence[0] for o in top.orderings} == gx.RECOMMENDED


def test_mri_readings_quote_the_real_report():
    pages = pdf_pages(REPO_ROOT / "inputs" / "mri_report.pdf")
    reading = mri_extraction()
    for item in [*reading.fields.values(), *reading.findings]:
        assert find_page(item.evidence_quote, pages) == item.page, item.evidence_quote
