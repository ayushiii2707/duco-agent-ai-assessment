"""One test per hand-computed number in docs/PLAN.md §4.

Expected to fail with NotImplementedError until the COB engine exists. xfail is strict,
so once the engine lands these must pass outright and the marker must be removed.
"""

import pytest

from duco.cob.optimizer import optimize
from duco.cob.settlement import run_strategy
from duco.schemas import Accumulators
from tests.golden import expected as gx

pytestmark = pytest.mark.xfail(
    raises=NotImplementedError, strict=True, reason="COB engine not implemented yet"
)

BOTH = [gx.PLAN_A, gx.PLAN_B]


def _other(policy_id):
    return gx.PLAN_B if policy_id == gx.PLAN_A else gx.PLAN_A


def _run(cases, schedules, pt_first=gx.PLAN_A, surgery_first=gx.PLAN_A):
    return run_strategy(
        cases,
        schedules,
        {
            gx.PT_CLAIM: [pt_first, _other(pt_first)],
            gx.SURGERY_CLAIM: [surgery_first, _other(surgery_first)],
        },
    )


def _adjudication(strategy, claim_id):
    return next(a for a in strategy.adjudications if a.claim_id == claim_id)


def _step(strategy, claim_id, policy_id):
    return next(s for s in _adjudication(strategy, claim_id).steps if s.policy_id == policy_id)


# --- Claim 1: Priya's physiotherapy ---------------------------------------------------


def test_pt_plan_a_admissible_is_capped_by_opd_limit(cases, schedules):
    step = _step(_run(cases, schedules), gx.PT_CLAIM, gx.PLAN_A)
    assert step.admissible_paise == gx.PT_A_ADMISSIBLE


def test_pt_plan_a_deductible(cases, schedules):
    step = _step(_run(cases, schedules), gx.PT_CLAIM, gx.PLAN_A)
    assert step.deductible_applied_paise == gx.PT_A_DEDUCTIBLE


def test_pt_plan_a_independent_payable(cases, schedules):
    step = _step(_run(cases, schedules), gx.PT_CLAIM, gx.PLAN_A)
    assert step.independent_payable_paise == gx.PT_A_PAYABLE


def test_pt_plan_b_independent_payable_is_the_wallet(cases, schedules):
    step = _step(_run(cases, schedules), gx.PT_CLAIM, gx.PLAN_B)
    assert step.independent_payable_paise == gx.PT_B_PAYABLE


@pytest.mark.parametrize("first", BOTH)
def test_pt_insurers_pay_24000_in_either_order(cases, schedules, first):
    pt = _adjudication(_run(cases, schedules, pt_first=first), gx.PT_CLAIM)
    assert pt.total_paid_paise == gx.PT_INSURERS_PAY


@pytest.mark.parametrize("first", BOTH)
def test_pt_priya_pays_6000_in_either_order(cases, schedules, first):
    pt = _adjudication(_run(cases, schedules, pt_first=first), gx.PT_CLAIM)
    assert pt.member_oop_paise == gx.PT_PRIYA_OOP


def test_pt_filing_deadline_is_30_days_after_last_session(cases, schedules):
    strategy = _run(cases, schedules)
    for policy_id in BOTH:
        assert _step(strategy, gx.PT_CLAIM, policy_id).filing_deadline == gx.PT_FILING_DEADLINE


# --- Rollover: accumulators after claim 1 ----------------------------------------------


def _after_pt(cases, schedules, policy_id):
    return _adjudication(_run(cases, schedules), gx.PT_CLAIM).accumulators_after[policy_id]


def test_plan_a_family_deductible_left_after_pt(cases, schedules):
    acc = _after_pt(cases, schedules, gx.PLAN_A)
    family_max = schedules[gx.PLAN_A].deductible.family_max_paise
    assert family_max - acc.family_deductible_met_paise == gx.A_FAMILY_DEDUCTIBLE_LEFT_AFTER_PT


def test_plan_a_sum_insured_left_after_pt(cases, schedules):
    acc = _after_pt(cases, schedules, gx.PLAN_A)
    si = schedules[gx.PLAN_A].sum_insured_paise
    assert si - acc.sum_insured_used_paise == gx.A_SI_LEFT_AFTER_PT


def test_plan_b_wallet_used_up_after_pt(cases, schedules):
    acc = _after_pt(cases, schedules, gx.PLAN_B)
    (wallet,) = schedules[gx.PLAN_B].opd_benefits
    used = acc.benefit_used_paise[Accumulators.usage_key(wallet.key, None)]
    assert wallet.limit_paise - used == gx.B_WALLET_LEFT_AFTER_PT


# --- Claim 2: Aarav's surgery ------------------------------------------------------------


def test_surgery_plan_a_deductible_is_the_rollover_remainder(cases, schedules):
    step = _step(_run(cases, schedules), gx.SURGERY_CLAIM, gx.PLAN_A)
    assert step.deductible_applied_paise == gx.SURGERY_A_DEDUCTIBLE


def test_surgery_plan_a_independent_payable(cases, schedules):
    step = _step(_run(cases, schedules), gx.SURGERY_CLAIM, gx.PLAN_A)
    assert step.independent_payable_paise == gx.SURGERY_A_PAYABLE


def test_surgery_plan_b_admissible_is_capped_by_sublimit(cases, schedules):
    step = _step(_run(cases, schedules), gx.SURGERY_CLAIM, gx.PLAN_B)
    assert step.admissible_paise == gx.SURGERY_B_ADMISSIBLE


def test_surgery_plan_b_deductible(cases, schedules):
    step = _step(_run(cases, schedules), gx.SURGERY_CLAIM, gx.PLAN_B)
    assert step.deductible_applied_paise == gx.SURGERY_B_DEDUCTIBLE


def test_surgery_plan_b_independent_payable(cases, schedules):
    step = _step(_run(cases, schedules), gx.SURGERY_CLAIM, gx.PLAN_B)
    assert step.independent_payable_paise == gx.SURGERY_B_PAYABLE


@pytest.mark.parametrize("first", BOTH)
def test_surgery_first_payer_pays(cases, schedules, first):
    row = gx.SURGERY_ORDERINGS[first]
    step = _step(_run(cases, schedules, surgery_first=first), gx.SURGERY_CLAIM, first)
    assert step.paid_paise == row.first_pays


@pytest.mark.parametrize("first", BOTH)
def test_surgery_second_payer_pays_the_balance(cases, schedules, first):
    row = gx.SURGERY_ORDERINGS[first]
    strategy = _run(cases, schedules, surgery_first=first)
    assert _step(strategy, gx.SURGERY_CLAIM, _other(first)).paid_paise == row.second_pays


@pytest.mark.parametrize("first", BOTH)
def test_surgery_aarav_pays_nothing(cases, schedules, first):
    row = gx.SURGERY_ORDERINGS[first]
    surgery = _adjudication(_run(cases, schedules, surgery_first=first), gx.SURGERY_CLAIM)
    assert surgery.member_oop_paise == row.aarav_oop


@pytest.mark.parametrize("first", BOTH)
def test_surgery_paid_at_discharge(cases, schedules, first):
    row = gx.SURGERY_ORDERINGS[first]
    surgery = _adjudication(_run(cases, schedules, surgery_first=first), gx.SURGERY_CLAIM)
    assert surgery.upfront_cash_paise == row.paid_at_discharge


@pytest.mark.parametrize("first", BOTH)
def test_remaining_sum_insured_after_both_claims(cases, schedules, first):
    row = gx.SURGERY_ORDERINGS[first]
    strategy = _run(cases, schedules, surgery_first=first)
    assert strategy.remaining_si_paise == row.remaining_si


# --- Family total and recommendation -----------------------------------------------------


@pytest.mark.parametrize("pt_first", BOTH)
@pytest.mark.parametrize("surgery_first", BOTH)
def test_family_pays_6000_under_every_ordering(cases, schedules, pt_first, surgery_first):
    strategy = _run(cases, schedules, pt_first=pt_first, surgery_first=surgery_first)
    assert strategy.total_oop_paise == gx.FAMILY_OOP


def test_optimizer_recommends_plan_a_first_for_both_claims(cases, schedules):
    strategies, recommendation = optimize(cases, schedules)
    top = next(s for s in strategies if s.strategy_id == recommendation.strategy_id)
    assert top.rank == 1
    assert {o.claim_id: o.sequence[0] for o in top.orderings} == gx.RECOMMENDED
