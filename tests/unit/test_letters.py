"""Pre-auth letters: drafting from validated state, the Part C checklist, review and render."""

import builtins
from datetime import date

import pytest

from duco import llm
from duco.compliance import regulations
from duco.compliance.letter_checklist import CHECKS, check_letter
from duco.config import REPO_ROOT, Settings, get_settings
from duco.outputs.letters import render
from duco.outputs.letters.draft import SURGEON, build_context, draft_letters, letter_text
from duco.outputs.letters.review import REVIEWED_SECTIONS, critique_letter
from duco.perception.pdf import pdf_pages
from duco.schemas import LetterReview, LetterStatus, ReviewFinding, Severity, TraceEventType
from tests.unit.letter_state import ACL, letter_state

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
    bare = build_context(state, CLAIM, today=TODAY)
    assert {"injury_documented", "mri_findings_verbatim"} <= _failed(letter, bare)


def test_only_planned_admissions_get_letters(state):
    with pytest.raises(ValueError, match="planned admission"):
        build_context(state, "CLM-PT-PRIYA")
    assert {x.claim_id for x in draft_letters(state, today=TODAY)} == {CLAIM}


# -- checklist -----------------------------------------------------------------------


def test_both_drafts_pass_every_check_against_the_real_mri(letters, ctx, pages):
    for letter in letters:
        results = check_letter(letter, ctx, mri_pages=pages)
        assert [r.item for r in results] == list(CHECKS)
        assert [r for r in results if not r.passed] == []


@pytest.mark.parametrize(
    ("key", "old", "new", "item"),
    [
        ("mri_findings", "lax, wavy", "lax, torn", "mri_findings_verbatim"),
        (
            "necessity",
            "- Treating surgeon's",
            "- Lachman test positive.\n- Treating surgeon's",
            "exam_not_invented",
        ),
        ("other_insurance", "₹4,00,500", "₹4,05,000", "amounts_match_engine"),
        ("estimate", "₹1,00,000", "₹10,000", "itemised_estimate"),
        ("timelines", "within three hours", "within two hours", "regulations_recorded"),
        (
            "request",
            "Part C).",
            "Part C), as the IRDAI (Health Insurance) Regulations, 2016 require.",
            "regulations_recorded",
        ),
        ("request", "We request", "Coinsurance aside, we request", "indian_terms"),
        ("codes", "S83.241A", "S83.511A", "codes_valid"),
        ("patient_policies", "INS2-GMC-2026-118202", "INS2", "both_policies_identified"),
        ("other_insurance", "as the primary", "as the first", "other_insurance_roles"),
        ("admission", "15/12/2026", "16/12/2026", "planned_admission"),
        ("assumptions", "(assumed)", "", "assumptions_labelled"),
        ("declarations", "fictional test data", "real data", "fictional_notice"),
    ],
)
def test_each_check_catches_its_failure(letters, ctx, pages, key, old, new, item):
    letter = letters[0]
    edited = _edit(letter, key, old, new) if old in _section(letter, key) else None
    if edited is None:  # the second letter carries the other-policy number in this section
        edited = _edit(letters[1], key, old, new)
    assert item in _failed(edited, ctx, pages)


def test_mri_quotes_fall_back_to_the_readers_quotes_without_the_pdf(letters, ctx):
    assert _failed(letters[0], ctx) == set()
    tampered = _edit(letters[0], "mri_findings", "lax, wavy", "lax, torn")
    assert "mri_findings_verbatim" in _failed(tampered, ctx)


# -- critique and review -----------------------------------------------------------------


class FakeReviewer:
    def __init__(self, findings=(), error=None):
        self.findings, self.error, self.calls = list(findings), error, []

    def __call__(self, *, system, content, schema):
        self.calls.append(content)
        if self.error:
            raise self.error
        return LetterReview(findings=self.findings)


def test_failed_checks_send_the_draft_back_with_hints(letters, ctx, pages):
    broken = _edit(letters[0], "other_insurance", "₹4,00,500", "₹4,05,000")
    result = critique_letter(broken, ctx, mri_pages=pages, structured=FakeReviewer())
    assert result.letter.status is LetterStatus.NEEDS_REVISION
    errors = [i for i in result.issues if i.retryable]
    assert [i.check for i in errors] == ["amounts_match_engine"]
    assert "settlement engine" in errors[0].hint
    assert (
        result.trace[-1].event is TraceEventType.DECISION and "redraft" in result.trace[-1].reason
    )


def test_review_findings_must_quote_the_letter(letters, ctx, pages):
    real = ReviewFinding(
        section_key="necessity",
        quote="in the same sitting as the ACL reconstruction",
        problem="sequence not stated in the estimate",
    )
    invented = ReviewFinding(
        section_key="examination", quote="Lachman test grade 3 positive", problem="unsupported"
    )
    reviewer = FakeReviewer([real, invented])
    result = critique_letter(letters[0], ctx, mri_pages=pages, structured=reviewer)
    assert result.letter.status is LetterStatus.DRAFT  # review findings never block alone
    warnings = [i for i in result.issues if i.severity is Severity.WARNING]
    assert len(warnings) == 1 and "sequence not stated" in warnings[0].message
    review = next(r for r in result.letter.checklist_results if r.item == "clinical_review")
    assert not review.passed
    logged = next(t for t in result.trace if t.reason.startswith("clinical review"))
    assert logged.detail["dropped_unquoted"] == ["Lachman test grade 3 positive"]


def test_reviewer_sees_clinical_sections_and_evidence_only(letters, ctx, pages):
    reviewer = FakeReviewer()
    result = critique_letter(letters[0], ctx, mri_pages=pages, structured=reviewer)
    evidence, sections = (block["text"] for block in reviewer.calls[0])
    assert ACL in evidence
    assert all(f"[{key}]" in sections for key in REVIEWED_SECTIONS)
    assert "Timelines" not in sections and "₹4,00,500" not in sections
    assert result.issues == [] and all(r.passed for r in result.letter.checklist_results)


def test_review_unavailable_goes_to_a_person_not_an_exception(letters, ctx, pages):
    reviewer = FakeReviewer(error=llm.LLMCacheMiss("offline"))
    result = critique_letter(letters[0], ctx, mri_pages=pages, structured=reviewer)
    assert result.letter.status is LetterStatus.DRAFT
    assert [(i.check, i.retryable) for i in result.issues] == [("clinical_review", False)]
    assert any(t.event is TraceEventType.ERROR for t in result.trace)


# -- render ------------------------------------------------------------------------------


def test_html_escapes_text_and_marks_placeholders(letters):
    hostile = _edit(letters[0], "hospital", "Dr. Rohan Mehta", "<script>x()</script>")
    html = render.render_html(hostile, hospital="Seaview")
    assert "<script>x()" not in html and "&lt;script&gt;" in html
    assert '<span class="placeholder">[to be completed by treating surgeon]</span>' in html
    assert "<blockquote>" in html and html.count("<ul>") >= 3


def test_body_html_nests_lists():
    html = render.body_html("intro\n- a\n  - b\n- c\n> quoted")
    assert str(html) == (
        "<p>intro</p>\n<ul>\n<li>a</li>\n<ul>\n<li>b</li>\n</ul>\n<li>c</li>\n</ul>\n"
        "<blockquote>quoted</blockquote>"
    )


def test_write_letter_html_and_optional_pdf(letters, tmp_path, monkeypatch):
    letter, artifacts, notes = render.write_letter(letters[0], tmp_path, pdf=False)
    assert [a.kind for a in artifacts] == ["letter_html"] and notes == []
    assert (tmp_path / "preauth_clm-surg-aarav_plan-a.html").read_text().startswith("<!DOCTYPE")

    import builtins

    real_import = builtins.__import__

    def no_pango(name, *args, **kwargs):
        if name == "weasyprint":
            raise OSError("cannot load library 'libpango-1.0-0'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(render, "get_settings", lambda: Settings(letter_pdf=True))
    monkeypatch.setattr(builtins, "__import__", no_pango)
    letter, artifacts, notes = render.write_letter(letters[0], tmp_path / "x")
    assert letter.pdf_path is None and len(artifacts) == 1
    assert "libpango" in notes[0]


def test_pdf_turned_off_never_loads_weasyprint(letters, tmp_path, monkeypatch):
    monkeypatch.setattr(render, "get_settings", lambda: Settings(letter_pdf=False))

    def no_weasyprint(name, *args, **kwargs):
        assert name != "weasyprint", "WeasyPrint must not load when letter PDFs are off"
        return real_import(name, *args, **kwargs)

    real_import = builtins.__import__
    monkeypatch.setattr(builtins, "__import__", no_weasyprint)
    letter, artifacts, notes = render.write_letter(letters[0], tmp_path)
    assert letter.pdf_path is None and [a.kind for a in artifacts] == ["letter_html"]
    assert "DUCO_LETTER_PDF=0" in notes[0]


def test_pdf_when_weasyprint_can_load(letters, tmp_path):
    if not get_settings().letter_pdf:
        pytest.skip("letter PDFs are turned off on this machine (DUCO_LETTER_PDF=0)")
    try:
        import weasyprint  # noqa: F401
    except (ImportError, OSError) as exc:
        pytest.skip(f"WeasyPrint system libraries missing: {exc}")
    letter, artifacts, notes = render.write_letter(letters[1], tmp_path)
    assert notes == [] and letter.pdf_path and artifacts[-1].kind == "letter_pdf"
    assert (tmp_path / "preauth_clm-surg-aarav_plan-b.pdf").read_bytes().startswith(b"%PDF")
