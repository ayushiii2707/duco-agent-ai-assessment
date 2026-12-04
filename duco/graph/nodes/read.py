"""Reading nodes: plan from the transcript, read every document, assemble and check the claims.

`extract` hands the readers' issues to `verify_extraction` through `validation_errors`;
`verify_extraction` adds the assembly and arithmetic checks and decides. Reader issues name
their document ("pt_invoice: ..."), so a retry re-reads only the documents that failed,
with the hints the checks wrote. A reader that can't be reached (offline cache miss, API
down) is not retried here: its document goes to a human.
"""

import hashlib
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from duco import llm
from duco.config import REPO_ROOT
from duco.graph.nodes.review import keep_confirmed
from duco.graph.nodes.routing import checked
from duco.graph.trace import note
from duco.perception.assemble import assemble
from duco.perception.pdf import ReadResult as MriResult
from duco.perception.pdf import pdf_pages, read_mri
from duco.perception.transcript import TranscriptResult, read_transcript
from duco.perception.vision import ReadResult as ImageResult
from duco.perception.vision import read_image
from duco.schemas import (
    AgentState,
    DocumentKind,
    Intent,
    Modality,
    PolicySchedule,
    Provider,
    SourceDocument,
    TaskPlan,
    TraceEventType,
    ValidationIssue,
)

Update = dict[str, Any]
MODALITIES = {
    ".png": Modality.IMAGE,
    ".jpg": Modality.IMAGE,
    ".jpeg": Modality.IMAGE,
    ".pdf": Modality.PDF,
    ".txt": Modality.TEXT,
}


@dataclass(frozen=True)
class Readers:
    """The document readers the graph calls; tests swap in replays of recorded readings."""

    image: Callable[..., ImageResult] = read_image
    pdf: Callable[..., MriResult] = read_mri
    transcript: Callable[..., TranscriptResult] = read_transcript


def discover_documents(inputs_dir: Path, root: Path = REPO_ROOT) -> list[SourceDocument]:
    """Every input whose file name is a document kind (pt_invoice.png, mri_report.pdf, …)."""
    kinds = {k.value for k in DocumentKind}
    documents = []
    for path in sorted(inputs_dir.iterdir()):
        modality = MODALITIES.get(path.suffix.lower())
        if modality is None or path.stem not in kinds:
            continue
        documents.append(
            SourceDocument(
                doc_id=path.stem,
                kind=DocumentKind(path.stem),
                modality=modality,
                path=str(path.relative_to(root)) if path.is_relative_to(root) else str(path),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                page_count=len(pdf_pages(path)) if modality is Modality.PDF else None,
            )
        )
    return documents


def intake_router(state: AgentState, *, readers: Readers, inputs_dir: Path) -> Update:
    """Find the documents and plan the task from the voice note (unless a plan was given)."""
    documents = discover_documents(inputs_dir)
    events = [
        note(
            TraceEventType.TOOL_CALL,
            f"found {len(documents)} input document(s)",
            documents={d.doc_id: d.modality for d in documents},
        )
    ]
    plan, extractions = state.task_plan, {}
    voice = [d for d in documents if d.kind is DocumentKind.VOICE_TRANSCRIPT]
    if voice:
        try:
            result = readers.transcript(voice[0])
        except llm.LLMError as exc:
            events.append(note(TraceEventType.ERROR, "voice note unreadable", error=str(exc)))
        else:
            extractions[voice[0].doc_id] = result.extraction
            events += result.trace
            events += [
                note(TraceEventType.DECISION, f"plan check: {i.message}", severity=i.severity)
                for i in result.issues
            ]
            if plan is None:
                plan = result.task_plan
                events.append(
                    note(
                        TraceEventType.DECISION,
                        "task plan from the voice note",
                        intents=plan.intents,
                    )
                )
            else:
                events.append(
                    note(TraceEventType.DECISION, "task plan given; voice note read for its facts")
                )
    if plan is None:
        plan = TaskPlan(
            intents=list(Intent),
            rationale="no readable voice note: every output the brief asks for",
        )
        events.append(note(TraceEventType.DECISION, plan.rationale, intents=plan.intents))
    return {"task_plan": plan, "documents": documents, "extractions": extractions, "trace": events}


def _hints_by_doc(issues: Iterable[ValidationIssue], doc_ids: list[str]) -> dict[str, list[str]]:
    hints: dict[str, list[str]] = {}
    for issue in issues:
        doc = next((d for d in doc_ids if issue.message.startswith(f"{d}:")), None)
        if issue.retryable and doc is not None:
            hints.setdefault(doc, []).append(issue.hint or issue.message)
    return hints


def extract(state: AgentState, *, readers: Readers) -> Update:
    """Read each bill and report; on a retry, only the documents whose checks failed."""
    documents = [d for d in state.documents if d.kind is not DocumentKind.VOICE_TRANSCRIPT]
    hints = _hints_by_doc(state.validation_errors, [d.doc_id for d in documents])
    redo = [d for d in documents if d.doc_id in hints] or documents
    extractions = dict(state.extractions)
    issues: list[ValidationIssue] = []
    events = []
    for doc in redo:
        try:
            if doc.modality is Modality.IMAGE:
                result = readers.image(doc, hints=hints.get(doc.doc_id, []))
            elif doc.modality is Modality.PDF:
                result = readers.pdf(doc)
            else:
                continue
        except llm.LLMError as exc:
            extractions.pop(doc.doc_id, None)
            issues.append(
                ValidationIssue(
                    node="verify_extraction",
                    check="reader_unavailable",
                    message=f"{doc.doc_id}: reader unavailable ({exc})",
                    retryable=False,
                )
            )
            continue
        extraction, kept = keep_confirmed(result.extraction, state.corrections)
        extractions[doc.doc_id] = extraction
        issues += result.issues
        events += result.trace + kept
    return {"extractions": extractions, "validation_errors": issues, "trace": events}


def verify_extraction(
    state: AgentState, *, schedules: dict[str, PolicySchedule], providers: list[Provider]
) -> Update:
    """Reader checks, then claim assembly, then each claim's line items against its total."""
    built = assemble(state.extractions, schedules, providers)
    issues = list(state.validation_errors) + built.issues
    issues += [
        ValidationIssue(
            node="verify_extraction",
            check="line_items_sum_to_total",
            message=f"{case.source_doc_ids[0]}: line items {case.line_items_total_paise} paise "
            f"!= stated total {case.total_paise} paise",
            hint="re-read the line item amounts and the stated total",
        )
        for case in built.cases
        if case.line_items_total_paise != case.total_paise
    ]
    if not built.cases and not issues:
        issues.append(
            ValidationIssue(
                node="verify_extraction",
                check="no_claims",
                message="no bill or estimate was found among the inputs",
                retryable=False,
            )
        )
    result = checked(state, "extract", issues)
    return {
        **result,
        "cases": built.cases,
        "people": built.people,
        "trace": built.trace + result.get("trace", []),
    }
