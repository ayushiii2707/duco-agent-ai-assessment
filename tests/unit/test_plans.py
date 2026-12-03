"""The plan JSONs must match the assumed schedules in docs/PLAN.md §3 exactly."""

from datetime import date
from decimal import Decimal

import pytest

from duco.insurers import load_plan_schedules
from duco.schemas import LimitBasis, Relationship


@pytest.fixture(scope="module")
def plans():
    return load_plan_schedules()


def test_both_plans_load(plans):
    assert set(plans) == {"PLAN-A", "PLAN-B"}


def test_members_and_relationships(plans):
    a, b = plans["PLAN-A"], plans["PLAN-B"]
    assert a.membership_for("priya-sen").relationship is Relationship.SELF
    assert a.membership_for("aarav-sen").relationship is Relationship.SPOUSE
    assert b.membership_for("aarav-sen").relationship is Relationship.SELF
    assert b.membership_for("priya-sen").relationship is Relationship.SPOUSE


@pytest.mark.parametrize(
    ("policy_id", "si", "per_person", "family", "copay", "room"),
    [
        ("PLAN-A", 5_00_000_00, 10_000_00, 15_000_00, Decimal(10), 5_000_00),
        ("PLAN-B", 3_00_000_00, 15_000_00, 25_000_00, Decimal(20), 3_000_00),
    ],
)
def test_core_terms(plans, policy_id, si, per_person, family, copay, room):
    plan = plans[policy_id]
    assert plan.floater
    assert plan.sum_insured_paise == si
    assert plan.deductible.per_person_paise == per_person
    assert plan.deductible.family_max_paise == family
    assert plan.copay_percent == copay
    assert plan.room_rent_cap.per_day_paise == room == si // 100


def test_only_plan_b_sublimits_ligament_reconstruction(plans):
    assert plans["PLAN-A"].sub_limits == []
    (sub_limit,) = plans["PLAN-B"].sub_limits
    assert sub_limit.cpt_codes == ["29888"]
    assert sub_limit.limit_paise == 2_50_000_00
    assert sub_limit.basis is LimitBasis.PER_EVENT


def test_opd_physiotherapy_terms(plans):
    (a,) = plans["PLAN-A"].opd_benefits
    assert (a.limit_paise, a.basis) == (20_000_00, LimitBasis.PER_PERSON_YEAR)
    assert a.deductible_applies and a.copay_applies and a.draws_from_sum_insured
    (b,) = plans["PLAN-B"].opd_benefits
    assert (b.limit_paise, b.basis) == (15_000_00, LimitBasis.PER_FAMILY_YEAR)
    assert not (b.deductible_applies or b.copay_applies or b.draws_from_sum_insured)


def test_surgeon_hospital_is_in_network_only_for_plan_a(plans):
    assert "PRV-HOSP-001" in plans["PLAN-A"].network_provider_ids
    assert "PRV-HOSP-001" not in plans["PLAN-B"].network_provider_ids


@pytest.mark.parametrize("policy_id", ["PLAN-A", "PLAN-B"])
def test_shared_assumed_terms(plans, policy_id):
    plan = plans[policy_id]
    assert plan.assumed
    assert plan.multiple_policies_clause.covers_amounts_disallowed_by_other_policy
    assert plan.multiple_policies_clause.settles_independently
    assert plan.claim_filing.pre_admission_intimation_hours == 48
    assert plan.claim_filing.reimbursement_filing_days == 30
    assert (plan.policy_year_start, plan.policy_year_end) == (date(2026, 4, 1), date(2027, 3, 31))
