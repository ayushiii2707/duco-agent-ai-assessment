"""The invariant checker accepts every engine result and catches each kind of violation."""

import pytest

from duco.cob.accumulators import start_of_year
from duco.cob.invariants import check_adjudication, check_strategy
from duco.cob.settlement import run_strategy
from tests.golden import expected as gx

A, B = gx.PLAN_A, gx.PLAN_B
COMBOS = [(pt, surgery) for pt in (A, B) for surgery in (A, B)]


def _other(policy_id):
    return B if policy_id == A else A


def _strategy(cases, schedules, pt_first=A, surgery_first=A):
    return run_strategy(
        cases,
        schedules,
        {
            gx.PT_CLAIM: [pt_first, _other(pt_first)],
            gx.SURGERY_CLAIM: [surgery_first, _other(surgery_first)],
        },
    )


def _checks(issues):
    return {issue.check for issue in issues}


@pytest.mark.parametrize(("pt_first", "surgery_first"), COMBOS)
def test_every_engine_result_holds_the_invariants(cases, schedules, pt_first, surgery_first):
    strategy = _strategy(cases, schedules, pt_first, surgery_first)
    assert check_strategy(strategy, schedules, start_of_year(schedules)) == []


def test_fixture_strategies_hold_the_invariants(strategies, schedules):
    for strategy in strategies:
        assert check_strategy(strategy, schedules, start_of_year(schedules)) == []


def _surgery_and_before(cases, schedules):
    strategy = _strategy(cases, schedules)
    pt, surgery = strategy.adjudications
    return surgery.model_copy(deep=True), pt.accumulators_after


def test_unbalanced_payments_are_caught(cases, schedules):
    surgery, before = _surgery_and_before(cases, schedules)
    surgery.member_oop_paise += 1
    assert "payments_plus_oop_equal_billed" in _checks(
        check_adjudication(surgery, schedules, before)
    )


def test_payer_above_its_independent_payable_is_caught(cases, schedules):
    surgery, before = _surgery_and_before(cases, schedules)
    surgery.steps[1].independent_payable_paise = surgery.steps[1].paid_paise - 1
    assert "payer_within_own_benefit" in _checks(check_adjudication(surgery, schedules, before))


def test_second_payer_above_the_balance_is_caught(cases, schedules):
    surgery, before = _surgery_and_before(cases, schedules)
    surgery.steps[1].balance_before_paise = surgery.steps[1].paid_paise - 1
    assert "second_payer_within_balance" in _checks(check_adjudication(surgery, schedules, before))


def test_decreasing_accumulators_are_caught(cases, schedules):
    surgery, before = _surgery_and_before(cases, schedules)
    surgery.accumulators_after[A].benefit_used_paise = {}
    assert "accumulators_never_decrease" in _checks(check_adjudication(surgery, schedules, before))


def test_exceeded_sum_insured_is_caught(cases, schedules):
    surgery, before = _surgery_and_before(cases, schedules)
    surgery.accumulators_after[B].sum_insured_used_paise = schedules[B].sum_insured_paise + 1
    assert "caps_never_exceeded" in _checks(check_adjudication(surgery, schedules, before))


def test_step_arithmetic_mismatch_is_caught(cases, schedules):
    surgery, before = _surgery_and_before(cases, schedules)
    surgery.steps[0].copay_paise += 100
    assert "step_arithmetic" in _checks(check_adjudication(surgery, schedules, before))


def test_issues_name_the_node_and_explain_the_fix(cases, schedules):
    surgery, before = _surgery_and_before(cases, schedules)
    surgery.member_oop_paise += 1
    (issue,) = check_adjudication(surgery, schedules, before)
    assert issue.node == "validate_math"
    assert gx.SURGERY_CLAIM in issue.message
    assert issue.hint
