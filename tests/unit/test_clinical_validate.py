"""Deterministic coding checks."""

import pytest

from duco.clinical.validate import check_case, check_choice
from duco.schemas import CodeChoice, CodeSystem, Severity

ICD, CPT = CodeSystem.ICD10CM, CodeSystem.CPT
RIGHT_ACL = "Complete tear of the anterior cruciate ligament, right knee."


def _with_line(case, line_id, **update):
    items = [i.model_copy(update=update) if i.line_id == line_id else i for i in case.line_items]
    return case.model_copy(update={"line_items": items})


@pytest.fixture
def pt(cases):
    return cases[0]


@pytest.fixture
def surgery(cases):
    return cases[1]


def _checks(issues):
    return {i.check for i in issues}


def test_fixture_cases_pass(cases):
    for case in cases:
        assert check_case(case) == []


def test_unsupported_pair_fails_the_crosswalk(surgery):
    case = _with_line(surgery, "SURG-1", icd10cm=["S83.241A"], who_icd10=["S83.2"])
    assert _checks(check_case(case)) == {"crosswalk"}


def test_secondary_only_code_cannot_lead(pt):
    case = _with_line(pt, "PT-1", icd10cm=["G89.29", "M54.50"])
    assert _checks(check_case(case)) == {"secondary_first"}


def test_sibling_codes_for_one_diagnosis_are_rejected(surgery):
    case = _with_line(surgery, "SURG-2", icd10cm=["S83.241A", "S83.231A"])
    assert "duplicate_diagnosis" in _checks(check_case(case))


def test_who_codes_must_follow_the_icd10cm_mapping(surgery):
    case = _with_line(surgery, "SURG-2", who_icd10=["S83.7"])
    assert _checks(check_case(case)) == {"who_mapping"}


def test_one_procedure_family_per_claim(surgery):
    case = _with_line(surgery, "SURG-1", cpt="29880", icd10cm=["S83.241A"], who_icd10=["S83.2"])
    assert _checks(check_case(case)) == {"duplicate_procedure"}


def test_uncoded_line_is_reported(surgery):
    assert _checks(check_case(_with_line(surgery, "SURG-1", cpt=None))) == {"line_coded"}


def _choice(code, system=ICD, quote=RIGHT_ACL, line_id="SURG-1"):
    return CodeChoice(
        system=system,
        code=code,
        line_id=line_id,
        evidence_quote=quote,
        source="mri_report",
        rationale="test",
    )


def _check(choice, retrieved=None, evidence=(RIGHT_ACL,)):
    retrieved = retrieved or {(choice.system, choice.code)}
    return check_choice(choice, retrieved=retrieved, evidence=evidence, line_ids={"SURG-1"})


def test_valid_choice_passes():
    assert _check(_choice("S83.511A")) == []


@pytest.mark.parametrize(
    ("choice", "kwargs", "check"),
    [
        (_choice("S83.999A"), {}, "code_exists"),
        (_choice("S83.51"), {}, "billable"),
        (_choice("S83.511A"), {"retrieved": {(ICD, "S83.519A")}}, "retrieved"),
        (_choice("S83.511A", quote="ACL rupture"), {}, "evidence_quote"),
        (_choice("S83.519A"), {}, "laterality"),
        (_choice("S83.512A"), {}, "laterality"),
        (_choice("S83.511A", line_id="SURG-9"), {}, "line_id"),
    ],
)
def test_invalid_choices_are_caught(choice, kwargs, check):
    issues = _check(choice, **kwargs)
    assert check in _checks(issues)
    assert all(i.severity is Severity.ERROR and i.retryable for i in issues)


def test_unstated_specificity_is_a_warning_for_human_review():
    quote = "Initial physiotherapy assessment"
    issues = _check(_choice("97162", system=CPT, quote=quote), evidence=(quote,))
    assert [(i.check, i.severity, i.retryable) for i in issues] == [
        ("specificity", Severity.WARNING, False)
    ]
