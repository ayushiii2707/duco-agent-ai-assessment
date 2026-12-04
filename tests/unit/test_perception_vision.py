"""Bill-image reading against the real mock images, with fake Hunter and Mapper readings."""

from datetime import date

import pytest

from duco.perception import vision
from duco.perception.reconcile import CORROBORATED, UNVERIFIED, VERIFIED
from duco.schemas import (
    DocumentKind,
    DocumentReading,
    Modality,
    QuotedField,
    QuotedLineItem,
    Severity,
    SourceDocument,
    TraceEventType,
)

PT = SourceDocument(
    doc_id="pt_invoice",
    kind=DocumentKind.PT_INVOICE,
    modality=Modality.IMAGE,
    path="inputs/pt_invoice.png",
)
EST = SourceDocument(
    doc_id="surgeon_estimate",
    kind=DocumentKind.SURGEON_ESTIMATE,
    modality=Modality.IMAGE,
    path="inputs/surgeon_estimate.jpg",
)
SESSIONS = [
    date(2026, 10, 5),
    date(2026, 10, 9),
    date(2026, 10, 12),
    date(2026, 10, 16),
    date(2026, 10, 19),
    date(2026, 10, 23),
    date(2026, 10, 26),
    date(2026, 10, 30),
    date(2026, 11, 2),
    date(2026, 11, 6),
    date(2026, 11, 9),
    date(2026, 11, 13),
    date(2026, 11, 16),
    date(2026, 11, 20),
]
LOG = "; ".join(f"{d:%a %d/%m/%Y}" for d in SESSIONS)


def _f(name, value, quote=None):
    return QuotedField(name=name, value=value, evidence_quote=quote or value)


def _li(description, amount, qty=None, dates=None):
    return QuotedLineItem(
        description=description,
        amount_text=amount,
        quantity_text=qty,
        dates_text=dates,
        evidence_quote=f"{description} {amount}",
    )


def pt_hunter(qty="14", total="₹30,000", log=LOG):
    return DocumentReading(
        fields=[
            _f("patient_name", "Priya Sen"),
            _f("provider_name", "Bandstand Physiotherapy Centre"),
            _f("invoice_date", "20/11/2026", "Invoice Date: 20/11/2026"),
            _f("amount_in_words", "Rupees Thirty Thousand only"),
            _f("session_log", log, "1.  Mon 05/10/2026"),
        ],
        line_items=[
            _li("Initial physiotherapy assessment (low complexity)", "2,000", "1", "05/10/2026"),
            _li(
                "Therapeutic exercise session, 45 min",
                "28,000",
                qty,
                "05/10/2026 - 20/11/2026 (log below)",
            ),
        ],
        total_text=total,
    )


def pt_mapper():
    return DocumentReading(
        fields=[
            _f("patient", "Priya Sen"),
            _f("invoice date", "20/11/2026"),
            _f("tax invoice / receipt", "Bandstand Physiotherapy Centre"),
            _f("session log (therapeutic exercise)", LOG),
            _f("amount in words", "Rupees Thirty Thousand only"),
        ],
        line_items=[
            _li("Initial physiotherapy assessment (low complexity)", "2,000"),
            _li("Therapeutic exercise session, 45 min", "28,000"),
        ],
        total_text="₹30,000",
    )


COLUMNS = {
    "Standard (3-bed)": ("1800/- per day", "3,20,000", "90,000", "4,10,000"),
    "Twin sharing": ("2500/- per day", "3,50,000", "1,00,000", "4,50,000"),
    "Single": ("4500/- per day", "3,90,000", "1,10,000", "5,00,000"),
}


def est_hunter(column="Twin sharing", planned="15/12/26 (Tue)", words=None):
    rate, acl, menisc, total = COLUMNS[column]
    return DocumentReading(
        fields=[
            _f("patient_name", "Aarav Sen"),
            _f("provider_name", "Seaview Orthopaedic & Sports Injury Hospital"),
            _f("planned_date", planned),
            _f("room_category", column),
            _f("room_rent_per_day", rate),
            _f("amount_in_words", words or "Twin opted - Rs. Four Lakh Fifty Thousand only"),
        ],
        line_items=[_li("ACL PKG", acl), _li("Meniscectomy", menisc)],
        total_text=total,
    )


def est_mapper(marked="Twin sharing", twin_acl="3,50,000", letterhead=True):
    cells = []
    for column, (rate, acl, menisc, total) in COLUMNS.items():
        if column == "Twin sharing":
            acl = twin_acl
        for row, amount in (("Bed charges", rate), ("ACL PKG", acl)):
            cells.append(_li(f"{row} | {column}", amount))
        cells += [_li(f"Meniscectomy | {column}", menisc), _li(f"Total | {column}", total)]
    return DocumentReading(
        fields=[
            _f("patient name", "Aarav Sen"),
            *(
                [_f("letterhead", "SEAVIEW ORTHOPAEDIC & SPORTS INJURY HOSPITAL")]
                if letterhead
                else []
            ),
            _f("date of admission", "15/12/26 (Tue)"),
            _f("note", "Twin opted - Rs. Four Lakh Fifty Thousand only"),
            *([_f("marked_column", marked)] if marked else []),
        ],
        line_items=cells,
    )


class Fake:
    """Answers the Hunter and Mapper calls by their system prompt; records each request."""

    def __init__(self, hunter, mapper):
        self.hunter, self.mapper = hunter, mapper
        self.calls = []

    def __call__(self, *, system, content, schema):
        self.calls.append({"system": system, "content": content})
        return self.mapper if system == vision.MAPPER_SYSTEM else self.hunter


def _read(doc, hunter, mapper, tmp_path, **kwargs):
    fake = Fake(hunter, mapper)
    result = vision.read_image(doc, prepared_dir=tmp_path, structured=fake, **kwargs)
    return result, fake


def _checks(result, severity=Severity.ERROR):
    return {i.check for i in result.issues if i.severity == severity}


# -- parsers -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "paise"),
    [
        ("₹3,50,000", 35_000_000),
        ("Rs. 4,50,000/-", 45_000_000),
        ("2500/- per day", 250_000),
        ("30,000.50", 3_000_050),
        ("1800", 180_000),
        ("3,50,", None),
        ("about 3 lakh", None),
        ("", None),
    ],
)
def test_parse_paise(text, paise):
    assert vision.parse_paise(text) == paise


@pytest.mark.parametrize(
    ("text", "paise"),
    [
        ("Rupees Thirty Thousand only", 3_000_000),
        ("Twin opted - Rs. Four Lakh Fifty Thousand only", 45_000_000),
        ("Rs. Four Lakh Fifty Thusand only", None),
        ("Paid in full", None),
        ("Rs. Four Lakh Fifty Thousand only", 45_000_000),
        ("One Crore Two Lakh Five Hundred and Ninety-Nine", 1_02_00_599 * 100),
        ("Five lakh", 50_000_000),
    ],
)
def test_words_to_paise(text, paise):
    assert vision.words_to_paise(text) == paise


def test_dates_and_weekdays():
    assert vision.parse_dates("15/12/26 (Tue)") == [date(2026, 12, 15)]
    assert vision.parse_dates("31/02/2026 and 05/10/2026") == [date(2026, 10, 5)]
    assert vision.weekday_mismatches("15/12/26 (Tue)") == []
    assert vision.weekday_mismatches("Mon 05/10/2026; Tue 09/10/2026") == ["Tue 09/10/2026"]


# -- PT invoice ------------------------------------------------------------------


def test_pt_invoice_verified_by_both_passes_and_arithmetic(tmp_path):
    result, fake = _read(PT, pt_hunter(), pt_mapper(), tmp_path)
    ex = result.extraction
    assert result.issues == []
    assert ex.arithmetic_ok and ex.passes_agree and ex.confidence == CORROBORATED
    assert ex.stated_total_paise.value == 3_000_000
    assessment, sessions = ex.line_items
    assert [li.amount_paise.value for li in ex.line_items] == [200_000, 2_800_000]
    assert sessions.units.value == 14
    assert sessions.dates_of_service.value == SESSIONS
    assert assessment.dates_of_service.value == [date(2026, 10, 5)]
    # Both passes see the same prepared image, not the raw scan.
    images = [c["content"][0] for c in fake.calls]
    assert images[0] == images[1] and images[0]["type"] == "input_image"


def test_session_count_must_match_the_log(tmp_path):
    result, _ = _read(PT, pt_hunter(qty="13"), pt_mapper(), tmp_path)
    assert "session_count" in _checks(result)
    assert result.extraction.confidence == UNVERIFIED


def test_misread_log_date_is_caught_by_its_weekday(tmp_path):
    log = LOG.replace("Fri 09/10/2026", "Fri 08/10/2026")
    result, _ = _read(PT, pt_hunter(log=log), pt_mapper(), tmp_path)
    assert "weekday" in _checks(result)


def test_lines_must_sum_to_the_total(tmp_path):
    result, _ = _read(PT, pt_hunter(total="₹36,000"), pt_mapper(), tmp_path)
    errors = _checks(result)
    assert {"arithmetic", "amount_in_words"} <= errors
    assert result.extraction.arithmetic_ok is False
    assert result.extraction.confidence == UNVERIFIED


# -- surgeon estimate ------------------------------------------------------------


def test_the_mapper_is_asked_for_unlabelled_text():
    # Found live: the hospital's name, the hand-written notes and the session log have no
    # label, so a transcription of "labelled values" skipped them and they went unchecked.
    for block in ("letterhead", "handwritten note", "list under a heading"):
        assert block in vision.MAPPER_SYSTEM


def test_a_hospital_name_only_the_hunter_saw_goes_to_review(tmp_path):
    result, _ = _read(EST, est_hunter(), est_mapper(letterhead=False), tmp_path)
    assert "passes_disagree" in _checks(result, Severity.WARNING)
    assert result.extraction.fields["provider_name"].confidence == pytest.approx(0.6)
    assert not result.extraction.passes_agree


def test_estimate_reads_the_marked_twin_column(tmp_path):
    result, _ = _read(EST, est_hunter(), est_mapper(), tmp_path)
    ex = result.extraction
    assert result.issues == []
    assert ex.passes_agree and ex.arithmetic_ok and ex.confidence == CORROBORATED
    assert ex.fields["room_category"].value == "Twin sharing"
    assert vision.parse_paise(ex.fields["room_rent_per_day"].value) == 250_000
    assert [li.amount_paise.value for li in ex.line_items] == [35_000_000, 10_000_000]
    assert ex.stated_total_paise.value == 45_000_000


def test_reading_the_wrong_column_is_an_error_even_when_it_adds_up(tmp_path):
    # The Single column sums correctly, so only the hand mark and the words catch it.
    result, _ = _read(EST, est_hunter(column="Single"), est_mapper(), tmp_path)
    errors = _checks(result)
    assert {"marked_column", "amount_in_words"} <= errors
    assert result.extraction.arithmetic_ok is True
    assert result.extraction.confidence == UNVERIFIED
    hints = [i.hint for i in result.issues if i.check == "marked_column"]
    assert hints and "ringed or ticked" in hints[0]


def test_no_mark_seen_by_the_mapper_blocks_the_column(tmp_path):
    result, _ = _read(EST, est_hunter(), est_mapper(marked=None), tmp_path)
    assert "marked_column" in _checks(result)


def test_handwritten_date_must_match_its_weekday(tmp_path):
    result, _ = _read(EST, est_hunter(planned="16/12/26 (Tue)"), est_mapper(), tmp_path)
    assert "weekday" in _checks(result)


def test_mapper_disagreement_on_an_amount_goes_to_review(tmp_path):
    result, _ = _read(EST, est_hunter(), est_mapper(twin_acl="3,30,000"), tmp_path)
    ex = result.extraction
    assert _checks(result) == set()
    assert "passes_disagree" in _checks(result, Severity.WARNING)
    assert not ex.passes_agree
    assert ex.line_items[0].amount_paise.confidence == VERIFIED
    assert ex.confidence == VERIFIED


# -- control flow ----------------------------------------------------------------


def test_retry_hints_go_to_the_hunter_only(tmp_path):
    hint = "find the bed category that is ringed or ticked by hand"
    _, fake = _read(EST, est_hunter(), est_mapper(), tmp_path, hints=[hint])
    hunter_call, mapper_call = fake.calls
    assert hint in hunter_call["content"][1]["text"]
    assert mapper_call["content"][1]["text"] == vision.MAPPER_PROMPT


def test_trace_records_preparation_both_passes_and_the_decision(tmp_path):
    result, _ = _read(EST, est_hunter(column="Single"), est_mapper(), tmp_path)
    events = [e.event for e in result.trace]
    assert events == [TraceEventType.TOOL_CALL] * 3 + [TraceEventType.DECISION]
    assert result.trace[0].detail["flattened"] is True
    assert "retry" in result.trace[-1].reason


def test_missing_required_fields_are_errors(tmp_path):
    hunter = est_hunter()
    hunter.fields = [f for f in hunter.fields if f.name != "planned_date"]
    result, _ = _read(EST, hunter, est_mapper(), tmp_path)
    assert "required_field" in _checks(result)


def test_only_bill_images_are_read(tmp_path):
    mri = SourceDocument(
        doc_id="mri_report",
        kind=DocumentKind.MRI_REPORT,
        modality=Modality.PDF,
        path="inputs/mri_report.pdf",
    )
    with pytest.raises(ValueError, match="no image reader"):
        vision.read_image(mri, prepared_dir=tmp_path, structured=Fake(None, None))
