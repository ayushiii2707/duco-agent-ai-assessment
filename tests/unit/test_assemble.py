"""Claim cases are assembled from what the readers really returned, not from hand-made cases."""

import pytest

from duco.cob.settlement import run_strategy
from duco.insurers import load_plan_schedules, load_providers
from duco.perception.assemble import assemble, display_name, person_id
from duco.schemas import CareSetting, DocumentExtraction, Extracted, Severity
from tests.conftest import load_fixture
from tests.unit.test_engine_matches_fixtures import _numbers

SCHEDULES = load_plan_schedules()
PROVIDERS = load_providers()


def live() -> dict[str, DocumentExtraction]:
    data = load_fixture("live_readings.json")["extractions"]
    return {e["doc_id"]: DocumentExtraction.model_validate(e) for e in data}


def run(extractions=None):
    return assemble(extractions or live(), SCHEDULES, PROVIDERS)


def with_field(extraction: DocumentExtraction, name: str, value: str | None) -> DocumentExtraction:
    fields = dict(extraction.fields)
    if value is None:
        fields.pop(name)
    else:
        fields[name] = Extracted[str](value=value, evidence_quote=value, source=extraction.doc_id)
    return extraction.model_copy(update={"fields": fields})


def test_the_live_readings_assemble_into_the_fixture_claims(cases):
    out = run()
    assert out.issues == []
    assert [p.person_id for p in out.people] == ["aarav-sen", "priya-sen"]
    want = {c.claim_id: c for c in cases}
    assert {c.claim_id for c in out.cases} == set(want)
    for case in out.cases:
        fixture = want[case.claim_id]
        for name in (
            "patient_id",
            "setting",
            "planned_date",
            "service_dates",
            "length_of_stay_days",
            "room_rent_per_day_paise",
            "total_paise",
            "source_doc_ids",
        ):
            assert getattr(case, name) == getattr(fixture, name), name
        assert case.provider.provider_id == fixture.provider.provider_id
        assert [(i.line_id, i.units, i.amount_paise) for i in case.line_items] == [
            (i.line_id, i.units, i.amount_paise) for i in fixture.line_items
        ]


def coded_like(cases, fixture_cases):
    """Benefit limits are matched by code, and coding is the next node's job: copy its answer."""
    codes = {
        (c.claim_id, i.line_id): {k: getattr(i, k) for k in ("cpt", "icd10cm", "who_icd10")}
        for c in fixture_cases
        for i in c.line_items
    }
    return [
        c.model_copy(
            update={
                "line_items": [
                    i.model_copy(update=codes[c.claim_id, i.line_id]) for i in c.line_items
                ]
            }
        )
        for c in cases
    ]


@pytest.mark.parametrize("index", range(4))
def test_coded_assembled_claims_settle_exactly_like_the_fixture_claims(cases, strategies, index):
    fixture = strategies[index]
    sequences = {o.claim_id: o.sequence for o in fixture.orderings}
    produced = run_strategy(coded_like(run().cases, cases), SCHEDULES, sequences)
    assert _numbers(produced.model_dump(mode="json")) == _numbers(fixture.model_dump(mode="json"))


def test_descriptions_quote_the_bill():
    by_id = {c.claim_id: c for c in run().cases}
    assert "Chronic low back pain" in by_id["CLM-PT-PRIYA"].description
    assert "ACL RECONSTRUCTION" in by_id["CLM-SURG-AARAV"].description


@pytest.mark.parametrize(
    ("name", "pid", "shown"),
    [
        ("AARAV SEN", "aarav-sen", "Aarav Sen"),
        ("Mr. Aarav  Sen", "aarav-sen", "Aarav Sen"),
        ("Ms Priya Sen", "priya-sen", "Priya Sen"),
    ],
)
def test_names_map_to_the_policy_person_ids(name, pid, shown):
    assert person_id(name) == pid
    assert display_name(name) == shown


def test_a_patient_on_no_policy_goes_to_a_human():
    readings = live()
    readings["pt_invoice"] = with_field(readings["pt_invoice"], "patient_name", "Rohan Das")
    out = run(readings)
    [problem] = out.issues
    assert problem.check == "patient_not_insured"
    assert problem.severity is Severity.WARNING and not problem.retryable


def test_an_unknown_provider_goes_to_a_human_and_drops_the_claim():
    readings = live()
    readings["pt_invoice"] = with_field(readings["pt_invoice"], "provider_name", "City Clinic")
    out = run(readings)
    assert [i.check for i in out.issues] == ["provider_unknown"]
    assert not out.issues[0].retryable
    assert [c.claim_id for c in out.cases] == ["CLM-SURG-AARAV"]


def test_an_unreadable_planned_date_is_retried_with_a_hint():
    readings = live()
    readings["surgeon_estimate"] = with_field(readings["surgeon_estimate"], "planned_date", "TBD")
    out = run(readings)
    [problem] = [i for i in out.issues if i.check == "planned_date"]
    assert problem.retryable and problem.hint
    # Without its claim the MRI has nothing to support, which a human must see.
    assert {i.check for i in out.issues} == {"planned_date", "mri_unmatched"}


@pytest.mark.parametrize(
    ("name", "text", "check"),
    [
        ("room_rent_per_day", "as per tariff", "room_rent"),
        ("length_of_stay", "short", "length_of_stay"),
    ],
)
def test_a_printed_but_unreadable_room_term_is_retried_not_dropped(name, text, check):
    readings = live()
    readings["surgeon_estimate"] = with_field(readings["surgeon_estimate"], name, text)
    out = run(readings)
    assert check in [i.check for i in out.issues if i.retryable]
    assert "CLM-SURG-AARAV" not in [c.claim_id for c in out.cases]


def test_a_missing_total_is_retried():
    readings = live()
    readings["pt_invoice"] = readings["pt_invoice"].model_copy(update={"stated_total_paise": None})
    out = run(readings)
    assert [(i.check, i.retryable) for i in out.issues] == [("stated_total", True)]


def test_an_mri_of_the_other_knee_goes_to_a_human():
    readings = live()
    mri = with_field(readings["mri_report"], "laterality", "LEFT")
    readings["mri_report"] = with_field(mri, "study", "MRI LEFT KNEE (non-contrast), 3.0 T")
    out = run(readings)
    [problem] = out.issues
    assert problem.check == "laterality_conflict" and not problem.retryable
    assert "left" in problem.message and "right" in problem.message


def test_a_scan_dated_after_the_admission_goes_to_a_human():
    readings = live()
    readings["mri_report"] = with_field(readings["mri_report"], "scan_date", "20/12/2026")
    assert [i.check for i in run(readings).issues] == ["scan_after_admission"]


def test_the_mri_is_linked_only_to_the_inpatient_claim():
    by_id = {c.claim_id: c for c in run().cases}
    assert by_id["CLM-SURG-AARAV"].source_doc_ids == ["surgeon_estimate", "mri_report"]
    assert by_id["CLM-PT-PRIYA"].source_doc_ids == ["pt_invoice"]
    assert by_id["CLM-SURG-AARAV"].setting is CareSetting.INPATIENT


def test_a_second_bill_for_the_same_patient_gets_its_own_claim_id():
    readings = live()
    readings["pt_invoice_2"] = readings["pt_invoice"].model_copy(update={"doc_id": "pt_invoice_2"})
    ids = sorted(c.claim_id for c in run(readings).cases)
    assert ids == ["CLM-PT-PRIYA", "CLM-PT-PRIYA-2", "CLM-SURG-AARAV"]


def test_the_trace_names_every_claim_and_its_documents():
    [event] = run().trace
    assert event.detail["claims"] == {
        "CLM-PT-PRIYA": ["pt_invoice"],
        "CLM-SURG-AARAV": ["surgeon_estimate", "mri_report"],
    }
