"""Delivery nodes: pre-auth letters and their checklist, then the files the user asked for.

The letters are drafted from templates and checked facts, so redrafting gives the same
letter: a failed checklist item goes to a person, not round the loop again. The optional
clinical review reads the letter with an LLM; when it cannot run (offline with no saved
reply) the letter is still delivered and the review gap goes to a person as a warning.
"""

from datetime import date
from pathlib import Path
from typing import Any

from duco.config import REPO_ROOT
from duco.graph.nodes.routing import checked
from duco.graph.trace import note
from duco.outputs import render
from duco.outputs.audio import LANGUAGES, Synthesise, edge_synthesise, write_briefing
from duco.outputs.letters import review
from duco.outputs.letters.draft import build_context, draft_letters
from duco.outputs.letters.render import write_letter
from duco.perception.pdf import pdf_pages
from duco.schemas import (
    AgentState,
    DocumentKind,
    Intent,
    Severity,
    TraceEventType,
    ValidationIssue,
)

Update = dict[str, Any]


def draft_letter(state: AgentState, *, today: date | None = None) -> Update:
    letters = draft_letters(state, today=today)
    return {
        "letters": letters,
        "trace": [
            note(
                TraceEventType.TOOL_CALL,
                f"drafted {len(letters)} pre-auth letter(s)",
                letters=[f"{x.claim_id}/{x.policy_id}" for x in letters],
            )
        ],
    }


def _mri_pages(state: AgentState) -> list[str] | None:
    doc = next((d for d in state.documents if d.kind is DocumentKind.MRI_REPORT), None)
    path = REPO_ROOT / doc.path if doc else None
    return pdf_pages(path) if path and path.exists() else None


def _warning_notes(issues: list[ValidationIssue]) -> list[Any]:
    return [
        note(TraceEventType.DECISION, f"for human review: {i.message}", check=i.check)
        for i in issues
    ]


def critique_letter(
    state: AgentState,
    *,
    reviewer: review.Structured | None,
    today: date | None = None,
) -> Update:
    """Run the Part C checklist (and the clinical review) on every letter."""
    pages = _mri_pages(state)
    letters, errors, events = [], [], []
    for letter in state.letters:
        ctx = build_context(state, letter.claim_id, today=today)
        result = review.critique_letter(letter, ctx, mri_pages=pages, structured=reviewer)
        letters.append(result.letter)
        events += result.trace
        errors += [
            i.model_copy(update={"retryable": False})
            for i in result.issues
            if i.severity is Severity.ERROR
        ]
        events += _warning_notes([i for i in result.issues if i.severity is Severity.WARNING])
    result = checked(state, "draft_letter", errors)
    return {**result, "letters": letters, "trace": events + result.get("trace", [])}


def _wanted(state: AgentState) -> set[Intent]:
    return set(state.task_plan.intents) if state.task_plan else set(Intent)


def render_outputs(
    state: AgentState,
    *,
    out_dir: Path,
    png: bool = True,
    synthesise: Synthesise = edge_synthesise,
    today: date | None = None,
) -> Update:
    """Write what the task plan asked for: visuals, letter files, the spoken briefing."""
    wanted = _wanted(state)
    outputs, events = [], []

    def notes(kind: str, found: list[str]) -> None:
        events.extend(note(TraceEventType.ERROR, f"{kind}: {n}") for n in found)

    if state.strategies and wanted & {Intent.COST_FLOW_VISUAL, Intent.OUT_OF_POCKET}:
        files, skipped = render.render_outputs(state, out_dir / "visuals", png=png)
        outputs += files
        notes("visuals", skipped)

    letters = []
    for letter in state.letters:
        hospital = next((c.provider.name for c in state.cases if c.claim_id == letter.claim_id), "")
        written, files, skipped = write_letter(letter, out_dir / "letters", hospital=hospital)
        letters.append(written)
        outputs += files
        notes("letters", skipped)

    if state.strategies and Intent.AUDIO_BRIEFING in wanted:
        asked = state.task_plan.briefing_languages if state.task_plan else list(LANGUAGES)
        languages = tuple(lang for lang in LANGUAGES if lang in asked) or ("en",)
        briefing = write_briefing(
            state, out_dir / "audio", languages=languages, synthesise=synthesise, today=today
        )
        outputs += briefing.artifacts
        events += briefing.trace
        notes("audio", briefing.notes)
        events += _warning_notes(briefing.issues)

    events.append(
        note(
            TraceEventType.DECISION,
            f"wrote {len(outputs)} output file(s)",
            kinds=sorted({o.kind for o in outputs}),
            asked=sorted(wanted),
        )
    )
    update: Update = {"outputs": outputs, "trace": events}
    if letters:
        update["letters"] = letters
    return update
