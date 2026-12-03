"""Pre-auth letters: drafting from validated state, the Part C checklist, review and render."""

from datetime import date

import pytest

from duco.compliance import regulations
from duco.compliance.letter_checklist import check_letter
from duco.config import REPO_ROOT
from duco.outputs.letters.draft import SURGEON, build_context, draft_letters, letter_text
from duco.perception.pdf import pdf_pages
from duco.schemas import LetterStatus
from tests.unit.letter_state import letter_state

TODAY = date(2026, 12, 4)
CLAIM = "CLM-SURG-AARAV"


@pytest.fixture(scope="module")
def pages():
    return pdf_pages(REPO_ROOT / "inputs" / "mri_report.pdf")


@pytest.fixture
def state():
    return letter_state()


@pytest.fixture
def ctx(state):
    return build_context(state, CLAIM, today=TODAY)


@pytest.fixture
def letters(state):
    return draft_letters(state, today=TODAY)


def _edit(letter, key, old, new):
    sections = [
        s.model_copy(update={"body": s.body.replace(old, new)}) if s.key == key else s
        for s in letter.sections
    ]
    assert sections != letter.sections, f"{old!r} not in section {key}"
    return letter.model_copy(update={"sections": sections})


def _failed(letter, ctx, pages=None):
    return {r.item for r in check_letter(letter, ctx, mri_pages=pages) if not r.passed}


def _section(letter, key):
    return next(s.body for s in letter.sections if s.key == key)


# -- drafting ----------------------------------------------------------------------


def test_one_letter_per_insurer_primary_first(letters):
    assert [(x.policy_id, x.claim_id) for x in letters] == [("PLAN-A", CLAIM), ("PLAN-B", CLAIM)]
    a, b = (letter_text(x) for x in letters)
    assert "Request for cashless pre-authorization" in a
    assert "Pre-admission intimation and balance claim" in b
    assert "You are the second insurer for this claim" in b and "second insurer" not in a
    assert all(x.status is LetterStatus.DRAFT for x in letters)


def test_amounts_come_from_the_engine(letters):
    body = _section(letters[0], "other_insurance")
    assert "Insurer1 (primary): ₹4,00,500, cashless" in body
    assert "Insurer2 (balance of ₹49,500): ₹49,500, by reimbursement" in body
    assert "- Patient: ₹0" in body


def test_timelines_differ_for_cashless_and_reimbursement(letters):
    cashless, balance = (regulations.cited_ids(_section(x, "timelines")) for x in letters)
    assert cashless == ["HI-15b", "HI-16a", "HI-16b", "HI-17c"]
    assert balance == ["PPI-B-docs", "PPI-B-15days"]


def test_exam_and_signatures_are_left_to_the_surgeon(letters):
    exam = _section(letters[0], "examination")
    assert exam.count(SURGEON) == 3 and "Lachman" in exam
    assert "Dr. Rohan Mehta" in _section(letters[0], "hospital")


def test_missing_readings_become_placeholders_not_guesses(ctx):
    state = letter_state(with_readings=False)
    letter = draft_letters(state, today=TODAY)[0]
    assert "findings not yet extracted" in _section(letter, "mri_findings")
    assert f"Treating surgeon: {SURGEON}" in _section(letter, "hospital")
    assert "indication [to be completed" in _section(letter, "necessity")


def test_only_planned_admissions_get_letters(state):
    with pytest.raises(ValueError, match="planned admission"):
        build_context(state, "CLM-PT-PRIYA")
    assert {x.claim_id for x in draft_letters(state, today=TODAY)} == {CLAIM}
