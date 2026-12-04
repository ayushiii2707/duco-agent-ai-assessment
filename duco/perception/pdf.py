"""MRI report extraction: a structured reading, an independent cited reading, quote checks.

1. `structured()` reads the report into a `DocumentReading` (fields + findings, each quoted).
2. `cited()` separately quotes every abnormal finding and impression item, verbatim.
3. Code checks each quote of both readings against the PDF's own text (pypdf) and takes its
   page from there; a quote that is not in the report is dropped. Then the two readings are
   compared. Agreement, not the model, sets confidence.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from pypdf import PdfReader

from duco import llm
from duco.config import REPO_ROOT
from duco.graph.trace import note
from duco.perception.reconcile import confidence, find_page, issue, mentions, overlaps
from duco.schemas import (
    DocumentExtraction,
    DocumentReading,
    Extracted,
    SourceDocument,
    TraceEvent,
    TraceEventType,
    ValidationIssue,
)

MRI_SYSTEM = """\
You read a radiology report for a health-insurance pre-authorization.
Return only what the report states. Never infer laterality, severity, chronicity or tear
pattern, and never add clinical facts.
Every evidence_quote must be copied verbatim from the report as one contiguous span, with no
ellipses or edits.
fields: use these names when the report states them: patient_name, age_sex, scan_date, study,
laterality, referring_doctor, injury_date, injury_mechanism. Copy dates as printed.
findings: one entry per abnormal finding and one per numbered impression item. name is the
structure or "impression N"; value is what the report says about it.
Leave line_items empty and total_text null.
"""
CITE_SYSTEM = (
    "You quote radiology reports precisely. Every cited_text is copied verbatim from the "
    "report as one contiguous span, exactly as printed: no paraphrase, ellipsis or edit."
)
CONTEXT_LINES = {
    "patient_name": "the patient's name",
    "age_sex": "age and sex",
    "referring_doctor": "the referring doctor",
    "scan_date": "the date of scan",
    "study": "the study",
    "injury_date": "the clinical history",
    "injury_mechanism": "the clinical history",
}
"""Each identification field the structured reading reads, and how the cited reading is asked
for its line. A field whose line is never quoted can't be corroborated and stays at 0.6.
Laterality is left out: "right" is in most finding lines, which must not be skipped as context,
and the study line already corroborates it."""
CONTEXT_FIELDS = tuple(CONTEXT_LINES)
CITE_PROMPT = (
    "Quote the lines that give the patient's name, age and sex, the referring doctor, the date "
    "of scan, the study and the clinical history, then every abnormal finding and every "
    "numbered impression item in this report, one passage each. For each give the claim in "
    "your words, the cited_text copied verbatim and its page. Do not summarise or add anything."
)
REQUIRED_FIELDS = ("patient_name", "scan_date", "study", "laterality")

Structured = Callable[..., DocumentReading]
Cited = Callable[..., list[llm.CitedPassage]]


@dataclass
class ReadResult:
    extraction: DocumentExtraction
    issues: list[ValidationIssue] = field(default_factory=list)
    """Errors retry the reading with their hint; warnings go to human review."""
    trace: list[TraceEvent] = field(default_factory=list)


def pdf_pages(path: Path) -> list[str]:
    return [page.extract_text() or "" for page in PdfReader(path).pages]


def read_mri(
    doc: SourceDocument,
    *,
    root: Path = REPO_ROOT,
    structured: Structured = llm.structured,
    cited: Cited = llm.cited,
) -> ReadResult:
    path = root / doc.path
    pages = pdf_pages(path)
    reading = structured(
        system=MRI_SYSTEM,
        content=[llm.pdf_block(path, title=doc.doc_id), llm.text_block("Read this MRI report.")],
        schema=DocumentReading,
    )
    passages = cited(
        system=CITE_SYSTEM,
        content=[llm.pdf_block(path, title=doc.doc_id), llm.text_block(CITE_PROMPT)],
    )
    # The model copies these itself, so only text found in the report counts as a reading.
    cited_texts = [p.cited_text for p in passages if find_page(p.cited_text, pages) is not None]
    invented = [p.cited_text for p in passages if find_page(p.cited_text, pages) is None]
    trace = [
        note(
            TraceEventType.TOOL_CALL,
            "structured reading of the MRI report",
            fields=[f.name for f in reading.fields],
            findings=len(reading.findings),
        ),
        note(
            TraceEventType.TOOL_CALL,
            "cited reading of the MRI report",
            passages=len(passages),
            not_in_report=invented,
        ),
    ]

    issues: list[ValidationIssue] = [
        issue(
            "cited_quote",
            f"{doc.doc_id}: the cited reading quoted text that is not in the report: '{text}'",
            warning=True,
        )
        for text in invented
    ]
    fields: dict[str, Extracted[str]] = {}
    for item in reading.fields:
        page = find_page(item.evidence_quote, pages)
        if page is None:
            issues.append(
                issue(
                    "evidence_quote",
                    f"{doc.doc_id}: quote for {item.name} is not in the report",
                    "copy the quote verbatim from the report",
                )
            )
        # Only the independent cited reading can corroborate a value, never its own quote.
        corroborated = any(mentions(text, item.value) for text in cited_texts)
        fields[item.name] = Extracted[str](
            value=item.value,
            evidence_quote=item.evidence_quote,
            source=doc.doc_id,
            page=page,
            confidence=confidence(page is not None, corroborated),
        )
    for name in REQUIRED_FIELDS:
        if name not in fields:
            issues.append(
                issue("required_field", f"{doc.doc_id}: {name} missing", f"read {name} if stated")
            )

    findings = []
    for item in reading.findings:
        page = find_page(item.evidence_quote, pages)
        agreed = any(overlaps(item.evidence_quote, text) for text in cited_texts)
        if page is None:
            issues.append(
                issue(
                    "evidence_quote",
                    f"{doc.doc_id}: finding '{item.name}' quote is not in the report",
                    "copy the finding verbatim from the report",
                )
            )
        elif not agreed:
            issues.append(
                issue(
                    "second_reading",
                    f"{doc.doc_id}: finding '{item.name}' was not found by the cited reading",
                    warning=True,
                )
            )
        findings.append(
            Extracted[str](
                value=item.evidence_quote,
                evidence_quote=item.evidence_quote,
                source=doc.doc_id,
                page=page,
                confidence=confidence(page is not None, agreed),
            )
        )
    if not findings:
        issues.append(issue("findings", f"{doc.doc_id}: no findings read", "list every finding"))
    # Cited lines that state a context field corroborate it rather than add a finding.
    context = [fields[name].value or "" for name in CONTEXT_FIELDS if name in fields]
    for text in cited_texts:
        if any(mentions(text, value) for value in context):
            continue
        if not any(overlaps(text, f.evidence_quote) for f in findings):
            issues.append(
                issue(
                    "missed_finding",
                    f"{doc.doc_id}: the cited reading found '{text}' "
                    "but the structured one did not",
                    warning=True,
                )
            )

    scores = [f.confidence for f in [*fields.values(), *findings]]
    extraction = DocumentExtraction(
        doc_id=doc.doc_id,
        kind=doc.kind,
        fields=fields,
        findings=findings,
        passes_agree=bool(findings)
        and all(f.confidence == 1.0 for f in findings)
        and not any(i.check == "missed_finding" for i in issues),
        confidence=min(scores, default=0.0),
    )
    errors = [i for i in issues if i.retryable]
    trace.append(
        note(
            TraceEventType.DECISION,
            "MRI reading verified" if not errors else f"MRI reading: {len(errors)} error(s), retry",
            passes_agree=extraction.passes_agree,
            confidence=extraction.confidence,
            issues=[i.message for i in issues],
        )
    )
    return ReadResult(extraction, issues, trace)
