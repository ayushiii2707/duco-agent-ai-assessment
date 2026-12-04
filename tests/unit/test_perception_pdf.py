"""MRI extraction against the real mock PDF, with fake model readings."""

import re

import pytest

from duco import llm
from duco.perception import pdf
from duco.schemas import (
    DocumentKind,
    DocumentReading,
    Modality,
    QuotedField,
    Severity,
    SourceDocument,
    TraceEventType,
)

DOC = SourceDocument(
    doc_id="mri_report",
    kind=DocumentKind.MRI_REPORT,
    modality=Modality.PDF,
    path="inputs/mri_report.pdf",
)
ACL = (
    "Complete tear of the anterior cruciate ligament in its mid-substance, with "
    "discontinuity of fibres and a lax, wavy residual stump."
)
MENISCUS = (
    "Oblique tear of the posterior horn of the medial meniscus extending to the inferior "
    "articular surface."
)
IMPRESSION_1 = "Complete tear of the anterior cruciate ligament, right knee."
IMPRESSION_2 = "Oblique tear of the posterior horn of the medial meniscus, right knee."


def _f(name, value, quote):
    return QuotedField(name=name, value=value, evidence_quote=quote)


FIELDS = [
    _f("patient_name", "Aarav Sen", "Patient: Aarav Sen"),
    _f("age_sex", "35 / M", "Age / Sex: 35 / M"),
    _f(
        "referring_doctor",
        "Dr. Rohan Mehta, MS (Ortho)",
        "Referred by: Dr. Rohan Mehta, MS (Ortho)",
    ),
    _f("scan_date", "12/11/2026", "Date of scan: 12/11/2026"),
    _f("study", "MRI RIGHT KNEE (non-contrast), 3.0 T", "MRI RIGHT KNEE (non-contrast), 3.0 T"),
    _f("laterality", "right", "MRI RIGHT KNEE"),
    _f(
        "injury_mechanism",
        "Twisting injury to the right knee while playing football",
        "Twisting injury to the right knee while playing football on 08/11/2026.",
    ),
]
FINDINGS = [
    _f("anterior cruciate ligament", "complete tear", ACL),
    _f("medial meniscus", "oblique tear of the posterior horn", MENISCUS),
    _f("impression 1", "complete ACL tear, right knee", IMPRESSION_1),
    _f("impression 2", "medial meniscus tear, right knee", IMPRESSION_2),
]


class Fakes:
    def __init__(self, reading, cited_texts):
        self.reading = reading
        self.passages = [llm.CitedPassage(claim=t, cited_text=t, page=None) for t in cited_texts]
        self.calls = {}

    def structured(self, **kwargs):
        self.calls["structured"] = kwargs
        return self.reading

    def cited(self, **kwargs):
        self.calls["cited"] = kwargs
        return self.passages


# Identification lines as the cited reading quotes them: whole PDF lines, not field quotes.
ID_LINES = (
    "Aarav Sen Age / Sex: 35 / M",
    "Referred by: Dr. Rohan Mehta, MS (Ortho)",
    "12/11/2026 Reported: 12/11/2026",
    "MRI RIGHT KNEE (non-contrast), 3.0 T",
    "Twisting injury to the right knee while playing football on 08/11/2026.",
)
CITED = (*ID_LINES, ACL, MENISCUS, IMPRESSION_1, IMPRESSION_2)


def _read(fields=FIELDS, findings=FINDINGS, cited=CITED):
    fakes = Fakes(DocumentReading(fields=list(fields), findings=list(findings)), cited)
    return pdf.read_mri(DOC, structured=fakes.structured, cited=fakes.cited), fakes


def _checks(result):
    return {(i.check, i.severity) for i in result.issues}


def test_agreeing_readings_are_fully_verified():
    result, _ = _read()
    ex = result.extraction
    assert result.issues == []
    assert ex.passes_agree and ex.confidence == 1.0
    assert [f.page for f in ex.findings] == [1, 1, 2, 2]
    assert ex.fields["laterality"].page == 1 and ex.fields["laterality"].confidence == 1.0
    assert [e.event for e in result.trace] == [TraceEventType.TOOL_CALL] * 2 + [
        TraceEventType.DECISION
    ]


def test_both_readings_are_sent_the_same_pdf():
    _, fakes = _read()
    assert fakes.calls["structured"]["schema"] is DocumentReading
    structured_doc = fakes.calls["structured"]["content"][0]
    cited_doc = fakes.calls["cited"]["content"][0]
    assert structured_doc["type"] == "input_file" and structured_doc["filename"] == "mri_report.pdf"
    assert structured_doc == cited_doc


def test_a_cited_quote_not_in_the_pdf_is_dropped_and_flagged():
    result, _ = _read(cited=(*CITED, "Grade III ACL rupture with instability."))
    assert ("cited_quote", Severity.WARNING) in _checks(result)
    assert result.extraction.passes_agree and result.extraction.confidence == 1.0
    (cited_call,) = [e for e in result.trace if e.detail.get("not_in_report") is not None]
    assert cited_call.detail["not_in_report"] == ["Grade III ACL rupture with instability."]


def test_an_invented_quote_is_an_error_with_zero_confidence():
    invented = _f("impression 3", "ACL rupture", "Grade III ACL rupture with instability.")
    result, _ = _read(findings=[*FINDINGS, invented])
    assert ("evidence_quote", Severity.ERROR) in _checks(result)
    assert result.extraction.findings[-1].confidence == 0.0
    assert result.extraction.confidence == 0.0


def test_a_missing_required_field_is_an_error():
    result, _ = _read(fields=[f for f in FIELDS if f.name != "laterality"])
    assert _checks(result) == {("required_field", Severity.ERROR)}


def test_a_finding_the_cited_reading_missed_goes_to_review():
    result, _ = _read(cited=(*ID_LINES, ACL, IMPRESSION_1, IMPRESSION_2))
    assert _checks(result) == {("second_reading", Severity.WARNING)}
    assert not result.extraction.passes_agree
    assert result.extraction.findings[1].confidence == pytest.approx(0.6)


def test_a_finding_the_structured_reading_missed_goes_to_review():
    result, _ = _read(findings=FINDINGS[:3])
    assert _checks(result) == {("missed_finding", Severity.WARNING)}
    assert not result.extraction.passes_agree


def test_a_field_is_not_corroborated_by_its_own_quote():
    result, _ = _read(cited=(ACL, MENISCUS, IMPRESSION_1, IMPRESSION_2))
    fields = result.extraction.fields
    assert fields["patient_name"].confidence == pytest.approx(0.6)
    assert fields["injury_mechanism"].confidence == pytest.approx(0.6)
    assert fields["laterality"].confidence == 1.0  # the impression says "right knee"
    assert result.extraction.confidence == pytest.approx(0.6)


def test_context_lines_are_not_reported_as_missed_findings():
    result, _ = _read()
    assert "missed_finding" not in {i.check for i in result.issues}


def test_the_cited_reading_is_asked_for_the_identification_lines():
    _, fakes = _read()
    prompt = fakes.calls["cited"]["content"][1]["text"]
    assert all(line in prompt for line in pdf.CONTEXT_LINES.values())


def test_every_field_the_structured_reading_reads_can_be_corroborated():
    # Found live: the referring doctor's line was never asked for, so it stayed at 0.6.
    names = re.search(
        r"fields: use these names when the report states them: ([^.]+)\.", pdf.MRI_SYSTEM
    )
    read = {n.strip() for n in names.group(1).replace("\n", " ").split(",")}
    assert read - {"laterality"} == set(pdf.CONTEXT_FIELDS)


def test_an_unquoted_referring_doctor_line_is_not_corroborated():
    result, _ = _read(cited=tuple(c for c in CITED if not c.startswith("Referred by")))
    assert result.extraction.fields["referring_doctor"].confidence == pytest.approx(0.6)
    assert result.extraction.confidence == pytest.approx(0.6)
