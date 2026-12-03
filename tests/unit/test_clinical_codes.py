"""Code tables, retrieval and the crosswalk."""

import json

import pytest

from duco.clinical.codes import DATA, lookup, retrieve, supports, table, time_based_units
from duco.schemas import CodeSystem

ICD, WHO, CPT = CodeSystem.ICD10CM, CodeSystem.WHO_ICD10, CodeSystem.CPT


def _top(system, text):
    return retrieve(system, text)[0].entry.code


def test_cpt_table_ships_only_the_six_codes_we_need():
    # CPT descriptors are AMA-licensed: a deliberately tiny, paraphrased subset.
    assert set(table(CPT)) == {"29888", "29881", "29880", "97161", "97162", "97110"}


def test_crosswalk_and_who_mappings_point_at_real_billable_codes():
    crosswalk = json.loads((DATA / "crosswalk.json").read_text())["supports"]
    for cpt, diagnoses in crosswalk.items():
        assert lookup(CPT, cpt) is not None
        for code in diagnoses:
            assert lookup(ICD, code).billable
    for entry in table(ICD).values():
        if entry.who_equivalent:
            assert lookup(WHO, entry.who_equivalent) is not None


def test_fixture_codes_exist_at_billable_length(cases):
    for case in cases:
        for item in case.line_items:
            assert lookup(CPT, item.cpt) is not None
            assert all(lookup(ICD, c).billable for c in item.icd10cm)
            assert all(lookup(WHO, c) is not None for c in item.who_icd10)


@pytest.mark.parametrize(
    ("text", "code"),
    [
        ("Complete tear of the anterior cruciate ligament, right knee.", "S83.511A"),
        ("Complete tear of the anterior cruciate ligament, left knee.", "S83.512A"),
        ("Complete tear of the anterior cruciate ligament.", "S83.519A"),
        ("Oblique tear of the posterior horn of the medial meniscus, right knee.", "S83.241A"),
        ("Bucket-handle tear of the medial meniscus, right knee.", "S83.211A"),
        ("Chronic low back pain (non-radicular)", "M54.50"),
    ],
)
def test_diagnosis_retrieval_codes_what_is_stated(text, code):
    assert _top(ICD, text) == code


def test_low_back_pain_offers_siblings_and_the_chronic_pain_code():
    codes = {c.entry.code for c in retrieve(ICD, "Chronic low back pain (non-radicular)", k=5)}
    assert codes == {"M54.50", "M54.51", "M54.59", "G89.29"}


def test_categories_are_never_candidates():
    assert all(c.entry.billable for c in retrieve(ICD, "anterior cruciate ligament", k=10))


@pytest.mark.parametrize(
    ("text", "code"),
    [
        ("Arthroscopic ACL reconstruction, package", "29888"),
        ("Arthroscopic medial meniscectomy", "29881"),
        ("Arthroscopic partial medial meniscectomy", "29881"),
        ("Arthroscopic meniscectomy, medial and lateral", "29880"),
        ("Physiotherapy evaluation, low complexity", "97161"),
        ("Initial physiotherapy assessment (moderate complexity)", "97162"),
        ("Therapeutic exercise session", "97110"),
    ],
)
def test_procedure_retrieval(text, code):
    assert _top(CPT, text) == code


def test_crosswalk_pairs_diagnoses_with_the_procedures_they_justify():
    assert supports("S83.511A", "29888")
    assert supports("S83.241A", "29881")
    assert supports("M54.50", "97110")
    assert not supports("S83.241A", "29888")
    assert not supports("G89.29", "97110")


def test_time_based_units():
    assert time_based_units("97110", 45) == 3
    assert time_based_units("97161", 30) is None
