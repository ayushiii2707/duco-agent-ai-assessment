"""Readers and a coder that replay what the live LLM calls returned, so graph runs are offline.

The replies were recorded from gpt-5.5 on 2026-12-04 (recordings/live_readings.json and
live_coding.json). The checks that run on them are the real ones; only the LLM is replayed.
`duco run --replay` and the tests use them, so a fresh clone runs the agent with no API key.
"""

import json
import re
from functools import cache
from pathlib import Path
from typing import Any

from duco.graph.build import Services
from duco.graph.nodes.read import Readers
from duco.graph.trace import note
from duco.perception.pdf import ReadResult as MriResult
from duco.perception.transcript import TranscriptResult
from duco.perception.vision import ReadResult as ImageResult
from duco.schemas import (
    CodingDecision,
    DocumentExtraction,
    SourceDocument,
    TaskPlan,
    TraceEventType,
)

RECORDINGS = Path(__file__).with_name("recordings")


@cache
def recorded(name: str) -> dict[str, Any]:
    return json.loads((RECORDINGS / name).read_text())


def _readings() -> dict[str, Any]:
    return recorded("live_readings.json")


def reading(doc_id: str) -> DocumentExtraction:
    data = {e["doc_id"]: e for e in _readings()["extractions"]}
    return DocumentExtraction.model_validate(data[doc_id])


def _replayed(doc: SourceDocument) -> list:
    return [note(TraceEventType.TOOL_CALL, f"replayed the recorded reading of {doc.doc_id}")]


def replay_image(doc: SourceDocument, *, hints=(), **_: Any) -> ImageResult:
    return ImageResult(reading(doc.doc_id), [], _replayed(doc))


def replay_pdf(doc: SourceDocument, **_: Any) -> MriResult:
    return MriResult(reading(doc.doc_id), [], _replayed(doc))


def replay_transcript(doc: SourceDocument, **_: Any) -> TranscriptResult:
    plan = TaskPlan.model_validate(_readings()["task_plan"])
    return TranscriptResult(plan, reading(doc.doc_id), [], _replayed(doc))


def replay_chooser(system: str, content: list[dict[str, Any]]) -> CodingDecision:
    text = json.dumps(content)
    claim_id = re.search(r"Claim (CLM-[A-Z0-9-]+)", text).group(1)
    decisions = json.loads(json.dumps(recorded("live_coding.json")["decisions"]))
    return CodingDecision.model_validate(decisions[claim_id])


def readers(**overrides: Any) -> Readers:
    base = {"image": replay_image, "pdf": replay_pdf, "transcript": replay_transcript}
    return Readers(**(base | overrides))


def services(**overrides: Any) -> Services:
    chooser = overrides.pop("chooser", replay_chooser)
    return Services(readers=readers(**overrides), chooser=chooser)
