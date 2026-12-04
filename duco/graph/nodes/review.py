"""Human review (PLAN §5.2): where a check the agent cannot clear on its own hands over to a person.

`human_review` is a LangGraph interrupt. The person sees the issues and the values in doubt,
with the text each was read from, and answers one of two ways:
- `{"action": "stop"}`: they take the case over; nothing more is settled or sent.
- `{"action": "continue", "corrections": {doc_id: {field: value}}}`: the corrected values are
  marked as confirmed by a person and the run goes back to the step that escalated, with its
  retries reset. A corrected reading is re-checked rather than re-read, and every correction
  is kept in the state so a later re-read cannot undo it.
An answer that can't be used is asked again, at most MAX_RETRIES times, like `approval_gate`.
"""

from typing import Any

from langgraph.types import interrupt

from duco.cob.money import format_inr
from duco.graph.nodes.routing import MAX_RETRIES
from duco.graph.trace import note
from duco.schemas import (
    AgentState,
    Corrections,
    DocumentExtraction,
    Extracted,
    ReviewAction,
    ReviewAnswer,
    TraceEvent,
    TraceEventType,
)

Update = dict[str, Any]

RESUMABLE = (
    "extract",
    "clinical_code",
    "fetch_coverage",
    "adjudicate",
    "draft_letter",
    "approval_gate",
    "submit_preauth",
    "handle_query",
)
"""Producers whose failures can escalate here; "continue" goes back to the one that did."""

TOTAL = "stated_total_paise"
LOW_CONFIDENCE = 0.9


# --- What the person is shown ------------------------------------------------------------


def _doc_ids_in_issues(state: AgentState) -> list[str]:
    named = {
        doc_id
        for issue in state.validation_errors
        for doc_id in state.extractions
        if issue.message.startswith(f"{doc_id}:")
    }
    return sorted(named)


def _shown(field: Extracted[Any], name: str, value: Any) -> dict[str, Any]:
    return {
        "field": name,
        "value": value,
        "shown_as": format_inr(value) if name == TOTAL and isinstance(value, int) else value,
        "evidence_quote": field.evidence_quote,
        "confidence": field.confidence,
    }


def _in_doubt(extraction: DocumentExtraction) -> list[dict[str, Any]]:
    """The stated total (what line items are checked against) and every low-confidence field."""
    values = []
    if extraction.stated_total_paise is not None:
        total = extraction.stated_total_paise
        values.append(_shown(total, TOTAL, total.value))
    values += [
        _shown(field, name, field.value)
        for name, field in extraction.fields.items()
        if field.confidence < LOW_CONFIDENCE
    ]
    return values


def review_request(state: AgentState) -> dict[str, Any]:
    """Built from the state alone: the node runs again from the top on resume."""
    documents = []
    for doc_id in _doc_ids_in_issues(state):
        extraction = state.extractions[doc_id]
        documents.append(
            {
                "doc_id": doc_id,
                "in_doubt": _in_doubt(extraction),
                "line_items": [
                    {
                        "description": item.description.value,
                        "amount": format_inr(item.amount_paise.value or 0),
                        "evidence_quote": item.amount_paise.evidence_quote,
                    }
                    for item in extraction.line_items
                ],
            }
        )
    return {
        "kind": "human_review",
        "question": "The agent could not clear these checks on its own. Correct the values "
        "and continue, or stop and handle the case yourself.",
        "escalated_from": state.failed_step,
        "issues": [
            {"check": i.check, "message": i.message, "hint": i.hint}
            for i in state.validation_errors
        ],
        "documents": documents,
        "answer_with": {
            "action": "stop or continue",
            "corrections": '{doc_id: {field or "stated_total_paise": value}} (optional)',
            "reviewer": "name",
            "note": "optional",
        },
    }


# --- Applying a person's corrections ----------------------------------------------------


def _correct(extraction: DocumentExtraction, name: str, value: str | int) -> DocumentExtraction:
    if name == TOTAL:
        if extraction.stated_total_paise is None:
            raise ValueError(f"{extraction.doc_id} has no stated total")
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError(f"{extraction.doc_id}.{TOTAL} must be whole paise, e.g. 3000000")
        total = extraction.stated_total_paise.model_copy(update={"value": value, "confidence": 1.0})
        return extraction.model_copy(update={"stated_total_paise": total})
    if name not in extraction.fields:
        raise ValueError(f"{extraction.doc_id} has no field {name!r}")
    if not isinstance(value, str):
        raise ValueError(f"{extraction.doc_id}.{name} must be text, as printed")
    field = extraction.fields[name].model_copy(update={"value": value, "confidence": 1.0})
    return extraction.model_copy(update={"fields": {**extraction.fields, name: field}})


def apply_corrections(
    extractions: dict[str, DocumentExtraction], corrections: Corrections, who: str
) -> tuple[dict[str, DocumentExtraction], list[TraceEvent]]:
    """Set each corrected value with full confidence; raises ValueError on one that can't apply."""
    out = dict(extractions)
    events = []
    for doc_id, changes in corrections.items():
        if doc_id not in out:
            raise ValueError(f"no document {doc_id!r}; known: {sorted(out)}")
        for name, value in changes.items():
            before = out[doc_id]
            old = before.stated_total_paise if name == TOTAL else before.fields.get(name)
            out[doc_id] = _correct(before, name, value)
            events.append(
                note(
                    TraceEventType.DECISION,
                    f"{doc_id}.{name} confirmed by {who}: {value!r}",
                    doc_id=doc_id,
                    field=name,
                    was=old.value if old else None,
                    now=value,
                    confirmed_by=who,
                )
            )
    return out, events


def keep_confirmed(
    extraction: DocumentExtraction, corrections: Corrections
) -> tuple[DocumentExtraction, list[TraceEvent]]:
    """Re-apply what a person confirmed to a fresh reading of the same document."""
    confirmed = corrections.get(extraction.doc_id)
    if not confirmed:
        return extraction, []
    try:
        doc = {extraction.doc_id: extraction}
        fixed, _ = apply_corrections(doc, {extraction.doc_id: confirmed}, "a person")
    except ValueError as exc:
        return extraction, [
            note(TraceEventType.ERROR, "a confirmed value no longer applies", error=str(exc))
        ]
    kept = note(
        TraceEventType.DECISION,
        f"{extraction.doc_id}: kept {len(confirmed)} value(s) a person confirmed",
        fields=sorted(confirmed),
    )
    return fixed[extraction.doc_id], [kept]


# --- The node and its router -------------------------------------------------------------


def human_review(state: AgentState) -> Update:
    """Pause for a person; nothing before `interrupt` has side effects."""
    answer = interrupt(review_request(state))
    try:
        review = ReviewAnswer.model_validate(answer)
        who = review.reviewer or "a person"
        extractions, corrected = apply_corrections(state.extractions, review.corrections, who)
    except ValueError as exc:  # pydantic's ValidationError is a ValueError too
        reason = exc.errors()[0]["msg"] if hasattr(exc, "errors") else str(exc)
        attempt = state.retries.get("human_review", 0) + 1
        return {
            "review": None,
            "retries": {"human_review": attempt},
            "trace": [
                note(TraceEventType.RESUME, "resumed with an unreadable answer", answer=answer),
                note(
                    TraceEventType.RETRY,
                    f"the review answer was not understood: {reason}",
                    attempt=attempt,
                    hint='answer with {"action": "stop"} or {"action": "continue", ...}',
                ),
            ],
        }

    if review.action is ReviewAction.STOP:
        return {
            "review": review,
            "retries": {"human_review": 0},
            "trace": [
                note(
                    TraceEventType.RESUME,
                    f"{who} took the case over: nothing more is settled or sent",
                    reviewer=review.reviewer,
                    note=review.note,
                )
            ],
        }

    step = state.failed_step
    merged = {**state.corrections}
    for doc_id, changes in review.corrections.items():
        merged[doc_id] = {**merged.get(doc_id, {}), **changes}
    resumed = note(
        TraceEventType.RESUME,
        f"{who} sent the run back to {step} with {len(corrected)} correction(s)",
        reviewer=review.reviewer,
        note=review.note,
    )
    return {
        "review": review,
        "extractions": extractions,
        "corrections": merged,
        "validation_errors": [],
        "retries": {"human_review": 0, **({step: 0} if step else {})},
        "trace": [resumed, *corrected],
    }


def route_after_review(state: AgentState) -> tuple[str, str]:
    review = state.review
    if review is None:
        if state.retries.get("human_review", 0) <= MAX_RETRIES:
            return "ask_again", "the answer was not understood; asking again"
        return "stop", "no usable answer: the case stays with a person"
    if review.action is ReviewAction.STOP:
        return "stop", "a person took the case over"
    step = state.failed_step
    if step == "extract" and review.corrections:
        return "recheck", "a person corrected the reading: checking it again, not re-reading"
    if step in RESUMABLE:
        return step, f"a person sent the run back to {step}"
    return "stop", "no step to go back to: the case stays with a person"
