from datetime import UTC, datetime
from decimal import Decimal

import pytest

from duco.insurers import fhir
from duco.insurers import mapping as m

NOW = datetime(2026, 12, 4, 10, 0, tzinfo=UTC)


def _comparable(case):
    """What survives the wire: the insurer learns network status itself, not from us."""
    provider = case.provider.model_copy(update={"city": "", "network_status": {}})
    return case.model_copy(
        update={"provider": provider, "source_doc_ids": [], "code_assignments": []}
    )


def _without_dates(case):
    lines = [li.model_copy(update={"dates_of_service": []}) for li in case.line_items]
    return case.model_copy(update={"service_dates": [], "line_items": lines})


def _round_trip(case, use):
    claim = m.claim_from_case(
        case, policy_id="PLAN-A", payer_sequence=["PLAN-A", "PLAN-B"], use=use, created=NOW
    )
    return m.case_from_claim(fhir.Claim.model_validate(claim.to_json()))


def test_planned_admission_round_trips_exactly_as_a_preauth(cases):
    surgery = cases[1]
    assert _round_trip(surgery, "preauthorization") == _comparable(surgery)


def test_opd_claim_round_trip_keeps_first_and_last_service_dates(cases):
    # One FHIR period per line keeps the first and last dates of service, which is all
    # settlement uses (processing order and the filing deadline).
    pt = cases[0]
    back = _round_trip(pt, "claim")
    assert back.processing_date == pt.processing_date
    assert max(back.service_dates) == max(pt.service_dates)
    assert _without_dates(back) == _without_dates(_comparable(pt))


def test_inpatient_claim_comes_back_as_incurred_not_planned(cases):
    surgery = cases[1]
    back = _round_trip(surgery, "claim")
    assert back.planned_date is None
    assert back.service_dates == [surgery.planned_date]
    assert back.processing_date == surgery.processing_date


def test_claim_carries_payer_order_prior_payment_and_attachments(cases):
    surgery = cases[1]
    claim = m.claim_from_case(
        surgery,
        policy_id="PLAN-B",
        payer_sequence=["PLAN-A", "PLAN-B"],
        use="preauthorization",
        created=NOW,
        prior_payer_paid_paise=40050000,
        attachments=["surgeon_estimate", "mri_report"],
    )
    assert [(i.sequence, i.focal, i.coverage.id) for i in claim.insurance] == [
        (1, False, "PLAN-A"),
        (2, True, "PLAN-B"),
    ]
    assert m.prior_payer_paid_paise(claim) == 40050000
    assert m.attachment_titles(claim) == ["surgeon_estimate", "mri_report"]
    assert claim.type.code(fhir.CLAIM_TYPE) == "institutional"
    assert {d.diagnosis_codeable_concept.code() for d in claim.diagnosis} >= {"S83.511A", "S83.5"}


def test_money_is_exact_rupees_and_never_a_float():
    assert m.money(45000000).value == Decimal("450000.00")
    assert m.to_paise(m.money(12345)) == 12345
    wire = m.money(1).to_json()
    assert wire == {"value": "0.01", "currency": "INR"}
    with pytest.raises(ValueError, match="paise"):
        m.to_paise(fhir.Money(value=Decimal("0.005")))


def test_ref_id_checks_the_resource_type():
    assert m.ref_id(m.patient_ref("priya-sen"), "Patient") == "priya-sen"
    with pytest.raises(ValueError):
        m.ref_id(m.coverage_ref("PLAN-A"), "Patient")
