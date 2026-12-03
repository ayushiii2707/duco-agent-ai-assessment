"""Settlement edge cases beyond the golden case (PLAN §2.3 order, one policy at a time)."""

from decimal import Decimal

import pytest

from duco.cob.accumulators import start_of_year
from duco.cob.settlement import adjudicate, run_strategy
from duco.schemas import Accumulators, Ordering, Position
from tests.golden import expected as gx

A, B = gx.PLAN_A, gx.PLAN_B


def _case(cases, claim_id):
    return next(c for c in cases if c.claim_id == claim_id)


def _surgery(cases, **changes):
    return _case(cases, gx.SURGERY_CLAIM).model_copy(update=changes, deep=True)


def _settle(case, schedules, sequence, accumulators=None):
    accumulators = accumulators or start_of_year(schedules)
    ordering = Ordering(claim_id=case.claim_id, sequence=sequence)
    return adjudicate(case, schedules, ordering, accumulators)


def _step(adjudication, policy_id):
    return next(s for s in adjudication.steps if s.policy_id == policy_id)


def test_steps_follow_the_irdai_order_arithmetic(cases, schedules):
    adj = _settle(_case(cases, gx.SURGERY_CLAIM), schedules, [B, A])
    for step in adj.steps:
        assert step.independent_payable_paise == (
            step.admissible_paise
            - step.deductible_applied_paise
            - step.copay_paise
            - step.cap_applied_paise
        )
    assert [s.position for s in adj.steps] == [Position.FIRST, Position.SECOND]


def test_room_above_the_cap_triggers_a_proportionate_deduction(cases, schedules):
    # ₹6,000/day against Plan A's ₹5,000 cap: 1/6 of the bill is deducted.
    surgery = _surgery(cases, room_rent_per_day_paise=gx.rs(6_000))
    step = _step(_settle(surgery, schedules, [A, B]), A)
    assert step.room_rent_deduction_paise == gx.rs(75_000)
    assert step.admissible_paise == gx.rs(3_75_000)
    assert any("room rent" in r.lower() for r in step.reasons)


def test_room_within_the_cap_has_no_deduction(cases, schedules):
    step = _step(_settle(_case(cases, gx.SURGERY_CLAIM), schedules, [A, B]), A)
    assert step.room_rent_deduction_paise == 0


def test_non_payable_items_are_removed_before_admissible(cases, schedules):
    surgery = _surgery(cases)
    surgery.line_items[1].non_payable = True  # pretend the ₹1,00,000 line is consumables
    step = _step(_settle(surgery, schedules, [A, B]), A)
    assert step.non_payable_paise == gx.rs(1_00_000)
    assert step.admissible_paise == gx.rs(3_50_000)


def test_deductible_never_exceeds_the_admissible_amount(cases, schedules):
    pt = _case(cases, gx.PT_CLAIM).model_copy(deep=True)
    pt.line_items = pt.line_items[:1]  # the ₹2,000 assessment only
    pt.total_paise = pt.line_items[0].amount_paise
    step = _step(_settle(pt, schedules, [A, B]), A)
    assert step.deductible_applied_paise == gx.rs(2_000)
    assert step.independent_payable_paise == 0


def test_sum_insured_left_caps_the_payable(cases, schedules):
    accumulators = start_of_year(schedules)
    accumulators[A] = Accumulators(policy_id=A, sum_insured_used_paise=gx.rs(4_00_000))
    step = _step(_settle(_case(cases, gx.SURGERY_CLAIM), schedules, [A, B], accumulators), A)
    # Fresh deductible: (4,50,000 - 10,000) × 90% = 3,96,000, capped at the ₹1,00,000 left.
    assert step.cap_applied_paise == gx.rs(2_96_000)
    assert step.independent_payable_paise == gx.rs(1_00_000)


def test_cashless_only_for_the_first_payer_in_network(cases, schedules):
    surgery = _case(cases, gx.SURGERY_CLAIM)
    a_first = _settle(surgery, schedules, [A, B])
    b_first = _settle(surgery, schedules, [B, A])
    assert [s.cashless for s in a_first.steps] == [True, False]
    assert [s.cashless for s in b_first.steps] == [False, False]
    assert _step(a_first, A).filing_deadline is None


def test_opd_is_never_cashless(cases, schedules):
    adj = _settle(_case(cases, gx.PT_CLAIM), schedules, [A, B])
    assert not any(s.cashless for s in adj.steps)
    assert adj.upfront_cash_paise == gx.PT_BILLED


def test_second_payer_with_nothing_left_files_nothing(cases, schedules):
    # A single cheap line Plan A covers in full once its deductible is already met.
    accumulators = start_of_year(schedules)
    accumulators[A] = Accumulators(
        policy_id=A,
        deductible_met_paise={"aarav-sen": gx.rs(10_000)},
        family_deductible_met_paise=gx.rs(15_000),
    )
    schedules = {
        k: v.model_copy(update={"copay_percent": Decimal("0")}) for k, v in schedules.items()
    }
    surgery = _surgery(cases)
    adj = _settle(surgery, schedules, [A, B], accumulators)
    b = _step(adj, B)
    assert (b.balance_before_paise, b.paid_paise) == (0, 0)
    assert adj.accumulators_after[B] == accumulators[B]


def test_patient_must_be_a_member_of_every_policy_in_the_sequence(cases, schedules):
    surgery = _surgery(cases, patient_id="someone-else")
    with pytest.raises(ValueError, match="not a member"):
        _settle(surgery, schedules, [A, B])


def test_unknown_policy_in_the_sequence_is_rejected(cases, schedules):
    with pytest.raises(ValueError, match="PLAN-Z"):
        _settle(_case(cases, gx.SURGERY_CLAIM), schedules, [A, "PLAN-Z"])


def test_claims_settle_in_processing_date_order_whatever_the_input_order(cases, schedules):
    sequences = {gx.PT_CLAIM: [A, B], gx.SURGERY_CLAIM: [A, B]}
    forward = run_strategy(cases, schedules, sequences)
    backward = run_strategy(list(reversed(cases)), schedules, sequences)
    assert [a.claim_id for a in backward.adjudications] == [gx.PT_CLAIM, gx.SURGERY_CLAIM]
    assert forward == backward


def test_starting_accumulators_are_not_mutated(cases, schedules):
    accumulators = start_of_year(schedules)
    snapshot = {k: v.model_copy(deep=True) for k, v in accumulators.items()}
    run_strategy(cases, schedules, {gx.PT_CLAIM: [A, B], gx.SURGERY_CLAIM: [A, B]}, accumulators)
    assert accumulators == snapshot
