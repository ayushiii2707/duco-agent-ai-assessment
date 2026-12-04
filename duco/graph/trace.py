"""Run trace: every node transition, tool call, retry and decision, as hash-chained JSONL.

Each event's `hash` covers its content plus the previous event's hash, so editing or
dropping a line breaks the chain (`verify_chain`).
"""

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from duco.schemas import TraceEvent, TraceEventType


def note(event: TraceEventType, reason: str, **detail: Any) -> TraceEvent:
    """A draft event for a node to return under `trace`; the graph stamps and writes it."""
    return TraceEvent(
        run_id="", seq=0, ts=datetime.now(UTC), event=event, reason=reason, detail=detail
    )


def _digest(event: TraceEvent) -> str:
    body = event.model_dump(mode="json", exclude={"hash"})
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


class TraceWriter:
    def __init__(self, run_id: str, path: Path) -> None:
        self.run_id = run_id
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._seq = 0
        self._last_hash = ""
        if path.exists() and (lines := path.read_text().splitlines()):
            # A resumed run (often in a new process) continues the same chain.
            last = TraceEvent.model_validate_json(lines[-1])
            self._seq, self._last_hash = last.seq + 1, last.hash

    def emit(
        self,
        event: TraceEventType,
        *,
        node: str | None = None,
        reason: str | None = None,
        detail: dict[str, Any] | None = None,
    ) -> TraceEvent:
        draft = TraceEvent(
            run_id=self.run_id,
            seq=self._seq,
            ts=datetime.now(UTC),
            event=event,
            node=node,
            reason=reason,
            detail=detail or {},
            prev_hash=self._last_hash,
        )
        stamped = draft.model_copy(update={"hash": _digest(draft)})
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(stamped.model_dump_json() + "\n")
        self._seq += 1
        self._last_hash = stamped.hash
        return stamped

    def stamp(self, draft: TraceEvent, *, node: str) -> TraceEvent:
        return self.emit(draft.event, node=node, reason=draft.reason, detail=draft.detail)


def read_trace(path: Path) -> list[TraceEvent]:
    return [TraceEvent.model_validate_json(line) for line in path.read_text().splitlines()]


def verify_chain(path: Path) -> bool:
    prev = ""
    for event in read_trace(path):
        if event.prev_hash != prev or event.hash != _digest(event):
            return False
        prev = event.hash
    return True
