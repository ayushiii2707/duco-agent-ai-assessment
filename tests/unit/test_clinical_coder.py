"""Retrieve-then-rank coding with a fake chooser standing in for the LLM."""

import pytest

from duco.clinical import coder
from duco.schemas import CodeChoice, CodeSystem, CodingDecision, Extracted, TraceEventType

ICD, CPT = CodeSystem.ICD10CM, CodeSystem.CPT
ACL = "Complete tear of the anterior cruciate ligament, right knee."
MENISCUS = "Oblique tear of the posterior horn of the medial meniscus, right knee."
LBP = "Chronic low back pain (non-radicular)"


def _evidence(text, source, page=None):
    return Extracted[str](value=text, evidence_quote=text, source=source, page=page)


def _uncoded(case):
    items = [
        i.model_copy(update={"cpt": None, "icd10cm": [], "who_icd10": []}) for i in case.line_items
    ]
    return case.model_copy(update={"line_items": items})


def _pick(system, code, line_id, quote, source):
    return CodeChoice(
        system=system,
        code=code,
        line_id=line_id,
        evidence_quote=quote,
        source=source,
        rationale="r",
    )


SURGERY_DECISION = CodingDecision(
    choices=[
        _pick(
            CPT, "29888", "SURG-1", "Arthroscopic ACL reconstruction, package", "surgeon_estimate"
        ),
        _pick(ICD, "S83.511A", "SURG-1", ACL, "mri_report"),
        _pick(CPT, "29881", "SURG-2", "Arthroscopic medial meniscectomy", "surgeon_estimate"),
        _pick(ICD, "S83.241A", "SURG-2", MENISCUS, "mri_report"),
    ]
)
PT_DECISION = CodingDecision(
    choices=[
        _pick(CPT, "97161", "PT-1", "Physiotherapy evaluation, low complexity", "pt_invoice"),
        _pick(CPT, "97110", "PT-2", "Therapeutic exercise session", "pt_invoice"),
        _pick(ICD, "M54.50", None, "Chronic low back pain", "pt_invoice"),
        _pick(ICD, "G89.29", None, "Chronic low back pain", "pt_invoice"),
    ]
)


class FakeChooser:
    def __init__(self, decision):
        self.decision = decision
        self.calls = []

    def __call__(self, system, content):
        self.calls.append((system, content))
        return self.decision


@pytest.fixture
def surgery(cases):
    return _uncoded(cases[1])


@pytest.fixture
def surgery_evidence():
    return [_evidence(ACL, "mri_report", 2), _evidence(MENISCUS, "mri_report", 2)]


def _codes(case):
    return [(i.cpt, i.icd10cm, i.who_icd10) for i in case.line_items]


def test_surgery_is_coded_like_the_fixture(cases, surgery, surgery_evidence):
    result = coder.code_case(surgery, surgery_evidence, FakeChooser(SURGERY_DECISION))
    assert result.errors == [] and result.review == []
    assert _codes(result.case) == _codes(cases[1])
    assert all(a.confidence == 1.0 for a in result.assignments)
    assert result.case.code_assignments == result.assignments


def test_pt_claim_level_diagnoses_apply_to_every_line(cases):
    pt = _uncoded(cases[0])
    result = coder.code_case(pt, [_evidence(LBP, "pt_invoice")], FakeChooser(PT_DECISION))
    assert result.errors == []
    assert _codes(result.case) == _codes(cases[0])


def test_prompt_shows_only_retrieved_candidates_and_the_evidence(surgery, surgery_evidence):
    chooser = FakeChooser(SURGERY_DECISION)
    coder.code_case(surgery, surgery_evidence, chooser)
    system, content = chooser.calls[0]
    text = content[0]["text"]
    assert "Never code from memory" in system
    assert "S83.511A" in text and "29881" in text and "29880" in text
    assert "page 2" in text and ACL in text
    assert "M54.50" not in text  # back-pain codes are not candidates for a knee claim


def test_retry_hints_go_into_the_prompt_only_on_a_retry(surgery, surgery_evidence):
    chooser = FakeChooser(SURGERY_DECISION)
    coder.code_case(surgery, surgery_evidence, chooser)
    coder.code_case(surgery, surgery_evidence, chooser, ["pick a listed code"])
    first, retry = (content[0]["text"] for _, content in chooser.calls)
    assert "failed these checks" not in first
    assert retry.startswith(first) and retry.endswith("- pick a listed code")


def _replace_last(choice):
    return SURGERY_DECISION.model_copy(update={"choices": [*SURGERY_DECISION.choices[:3], choice]})


def test_a_code_from_memory_is_rejected_and_not_applied(surgery, surgery_evidence):
    from_memory = _pick(ICD, "M54.50", "SURG-2", MENISCUS, "mri_report")
    result = coder.code_case(surgery, surgery_evidence, FakeChooser(_replace_last(from_memory)))
    assert {e.check for e in result.errors} == {"retrieved", "diagnosis"}
    assert "M54.50" not in {a.code for a in result.assignments}
    assert all(e.retryable for e in result.errors)


def test_an_unstated_tear_pattern_goes_to_human_review(surgery, surgery_evidence):
    complex_tear = _pick(ICD, "S83.231A", "SURG-2", MENISCUS, "mri_report")
    result = coder.code_case(surgery, surgery_evidence, FakeChooser(_replace_last(complex_tear)))
    assert result.errors == []
    assert [r.check for r in result.review] == ["specificity"]
    assert {a.code: a.confidence for a in result.assignments}["S83.231A"] == 0.5


def test_unstated_evaluation_complexity_goes_to_human_review(cases):
    pt = _uncoded(cases[0])
    items = [
        i.model_copy(update={"description": "Initial physiotherapy assessment"})
        if i.line_id == "PT-1"
        else i
        for i in pt.line_items
    ]
    pt = pt.model_copy(update={"line_items": items})
    choices = [
        _pick(CPT, "97161", "PT-1", "Initial physiotherapy assessment", "pt_invoice"),
        *PT_DECISION.choices[1:],
    ]
    result = coder.code_case(
        pt, [_evidence(LBP, "pt_invoice")], FakeChooser(CodingDecision(choices=choices))
    )
    assert result.errors == []
    assert [r.check for r in result.review] == ["specificity"]
    confidence = {a.code: a.confidence for a in result.assignments}
    assert confidence["97161"] == 0.5 and confidence["97110"] == 1.0


def test_llm_review_notes_lower_confidence(surgery, surgery_evidence):
    decision = SURGERY_DECISION.model_copy(
        update={"needs_human_review": ["S83.241A: tear pattern"]}
    )
    result = coder.code_case(surgery, surgery_evidence, FakeChooser(decision))
    assert {a.code: a.confidence for a in result.assignments}["S83.241A"] == 0.5
    assert [r.check for r in result.review] == ["llm_review"]


def test_coding_is_traced(surgery, surgery_evidence):
    result = coder.code_case(surgery, surgery_evidence, FakeChooser(SURGERY_DECISION))
    assert [e.event for e in result.trace] == [
        TraceEventType.TOOL_CALL,
        TraceEventType.TOOL_CALL,
        TraceEventType.DECISION,
    ]
    assert result.trace[0].detail["procedures"]["SURG-1"][0] == "29888"


def test_llm_chooser_asks_for_a_coding_decision(monkeypatch):
    seen = {}

    def fake_structured(*, system, content, schema, model=None):
        seen["schema"] = schema
        return CodingDecision(choices=[])

    monkeypatch.setattr(coder.llm, "structured", fake_structured)
    assert coder.llm_chooser("s", []) == CodingDecision(choices=[])
    assert seen["schema"] is CodingDecision
