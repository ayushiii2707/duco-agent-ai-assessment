"""Runs the agent for the Streamlit app, off the UI thread, and reads its trace while it works.

Nothing here imports streamlit: a `RunSession` is plain Python that the page keeps in
`st.session_state`. The graph runs in a worker thread (a run takes seconds, longer with PNG
charts) while the page polls `trace.jsonl`. With `sync=True` the work happens inline, which is
what the tests use. Money is never computed here; the engine's values come through the state.
"""

import os
import shutil
import tempfile
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any

from duco import runs
from duco.config import get_settings
from duco.graph.build import Run, new_run_id
from duco.graph.nodes.read import MODALITIES
from duco.graph.trace import read_trace
from duco.schemas import AgentState, DocumentKind, TraceEvent

REQUIRED_DOCUMENTS = tuple(k.value for k in DocumentKind)
"""File stems the agent recognises: pt_invoice, mri_report, surgeon_estimate, voice_transcript."""

ALLOWED_SUFFIXES: dict[str, tuple[str, ...]] = {
    "pt_invoice": (".png", ".jpg", ".jpeg"),
    "mri_report": (".pdf",),
    "surgeon_estimate": (".png", ".jpg", ".jpeg"),
    "voice_transcript": (".txt",),
}

_ORIGINAL_OFFLINE = os.environ.get("DUCO_OFFLINE")


def apply_mode(replay: bool) -> None:
    """Replay is offline end to end (recorded readings, pre-rendered audio, no speech service).

    Live restores whatever the environment had before this app touched it.
    """
    if replay:
        os.environ["DUCO_OFFLINE"] = "1"
    elif _ORIGINAL_OFFLINE is None:
        os.environ.pop("DUCO_OFFLINE", None)
    else:
        os.environ["DUCO_OFFLINE"] = _ORIGINAL_OFFLINE
    get_settings.cache_clear()


def live_available() -> bool:
    return get_settings().openai_api_key is not None


def rupees_to_paise(rupees: float) -> int:
    """Unit conversion for a number box the person types rupees into; not a money calculation."""
    return int((Decimal(str(rupees)) * 100).quantize(Decimal(1), rounding=ROUND_HALF_UP))


# --- Uploaded documents ----------------------------------------------------------------------


def check_uploads(names: list[str]) -> tuple[dict[str, str], list[str]]:
    """Map each uploaded file name to a document kind; also list what is wrong or missing."""
    found: dict[str, str] = {}
    problems: list[str] = []
    for name in names:
        stem, suffix = Path(name).stem, Path(name).suffix.lower()
        if stem not in ALLOWED_SUFFIXES:
            problems.append(
                f"{name}: not a document the agent knows. Name it one of "
                f"{', '.join(REQUIRED_DOCUMENTS)}."
            )
        elif suffix not in ALLOWED_SUFFIXES[stem] or suffix not in MODALITIES:
            allowed = " or ".join(ALLOWED_SUFFIXES[stem])
            problems.append(f"{name}: {stem} must be {allowed}.")
        elif stem in found:
            problems.append(f"{name}: a second {stem}; keep one.")
        else:
            found[stem] = name
    problems += [f"Missing {stem}." for stem in REQUIRED_DOCUMENTS if stem not in found]
    return found, problems


def save_uploads(files: Mapping[str, bytes]) -> Path:
    """Write uploaded files into a fresh temp directory, to pass as `inputs_dir`."""
    folder = Path(tempfile.mkdtemp(prefix="duco-inputs-"))
    for name, data in files.items():
        (folder / name).write_bytes(data)
    return folder


def discard_uploads(folder: Path) -> None:
    shutil.rmtree(folder, ignore_errors=True)


# --- The trace, read while it is being written -------------------------------------------------


def read_trace_safely(path: Path) -> list[TraceEvent]:
    """Events so far; a half-written last line is left for the next poll."""
    if not path.exists():
        return []
    events = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            events.append(TraceEvent.model_validate_json(line))
        except ValueError:
            break
    return events


def trace_of(path: Path) -> list[TraceEvent]:
    return read_trace(path) if path.exists() else []


# --- A run and the thread it works in ----------------------------------------------------------


@dataclass
class RunSession:
    run_id: str
    options: runs.RunOptions
    runs_dir: Path
    sync: bool = False
    run: Run | None = None
    state: AgentState | None = None
    pending: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None
    rounds: int = 0
    """How many times a person has answered: widget keys use it so old answers don't linger."""
    _thread: threading.Thread | None = field(default=None, repr=False)

    @property
    def trace_path(self) -> Path:
        return self.runs_dir / self.run_id / "trace.jsonl"

    @property
    def busy(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def paused_for(self) -> str | None:
        """`approval`, `human_review`, or None when the run is finished."""
        return self.pending[0].get("kind") if self.pending else None

    def _work(self, job: Callable[[], Run]) -> None:
        apply_mode(self.options.replay)
        try:
            self.run = job()
            self.state, self.pending = self.run.state, list(self.run.pending)
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"

    def _launch(self, job: Callable[[], Run]) -> None:
        self.error = None
        if self.sync:
            self._work(job)
            return
        self._thread = threading.Thread(target=self._work, args=(job,), daemon=True)
        self._thread.start()

    @classmethod
    def begin(cls, options: runs.RunOptions, runs_dir: Path, *, sync: bool = False) -> "RunSession":
        session = cls(new_run_id(), options, runs_dir, sync)
        session._launch(lambda: runs.start(options, run_id=session.run_id, runs_dir=runs_dir))
        return session

    @classmethod
    def reopen(cls, run_id: str, runs_dir: Path) -> "RunSession":
        """An earlier run, paused or finished, rebuilt from its checkpoints."""
        options = runs.load_options(run_id, runs_dir)
        session = cls(run_id, options, runs_dir, sync=True)
        session._launch(lambda: runs.resume(run_id, runs_dir=runs_dir))
        return session

    def answer(self, reply: dict[str, Any]) -> None:
        """Give the paused run a person's answer; it continues from where it stopped."""
        run = self.run
        if run is None or not self.pending:
            raise RuntimeError("the run is not waiting for an answer")
        self.rounds += 1

        def job() -> Run:
            run.resume(reply)
            return run

        self._launch(job)


def earlier_runs(runs_dir: Path, limit: int = 20) -> list[str]:
    """Run ids that can be reopened (newest first)."""
    if not runs_dir.exists():
        return []
    found = [
        p.name
        for p in runs_dir.iterdir()
        if (p / runs.OPTIONS).exists() and (p / "checkpoints.sqlite").exists()
    ]
    return sorted(found, reverse=True)[:limit]
