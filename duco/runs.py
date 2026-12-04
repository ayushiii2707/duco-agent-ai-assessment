"""Durable runs: start a run with named options, and resume it later, from any process.

The options a run starts with are written to runs/<id>/run.json. Resuming rebuilds the graph
with the same options (variant, insurer scenario, replay, inputs) on the run's checkpoints
(runs/<id>/checkpoints.sqlite), and the trace continues the same hash chain.
"""

from pathlib import Path
from typing import Any

from duco import scenarios
from duco.config import get_settings
from duco.graph import replay
from duco.graph.build import Run, new_run_id, reopen_run, start_run
from duco.schemas import Contract

OPTIONS = "run.json"


class RunOptions(Contract):
    query: str = ""
    scenario: str = "main"
    """How the mock insurers behave (duco.insurers.faults.SCENARIOS)."""
    variant: str | None = None
    """A scenario variant from scenarios/; it sets the insurer scenario and replays readings."""
    replay: bool = False
    """Read and code with the recorded live replies: no API key, no network."""
    png: bool = True
    inputs_dir: str | None = None
    """Where the four documents are; defaults to inputs/."""

    def graph_kwargs(self) -> dict[str, Any]:
        """`start_run`/`reopen_run` arguments for these options."""
        kwargs: dict[str, Any] = {"scenario": self.scenario, "png": self.png}
        if self.inputs_dir:
            kwargs["inputs_dir"] = Path(self.inputs_dir)
        if self.replay:
            kwargs |= {"services": replay.services(), "reviewer": None}
        if self.variant:
            kwargs |= scenarios.run_kwargs(scenarios.load(self.variant))
        return kwargs


def _run_dir(run_id: str, runs_dir: Path | None) -> Path:
    return (runs_dir or get_settings().runs_dir) / run_id


def start(options: RunOptions, *, run_id: str | None = None, runs_dir: Path | None = None) -> Run:
    """Save the options, then run until the graph finishes or pauses for a person."""
    run_id = run_id or new_run_id()
    run_dir = _run_dir(run_id, runs_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / OPTIONS).write_text(options.model_dump_json(indent=2))
    return start_run(
        user_query=options.query, run_id=run_id, runs_dir=runs_dir, **options.graph_kwargs()
    )


def load_options(run_id: str, runs_dir: Path | None = None) -> RunOptions:
    path = _run_dir(run_id, runs_dir) / OPTIONS
    if not path.exists():
        raise FileNotFoundError(f"no run {run_id!r}: {path} is missing")
    return RunOptions.model_validate_json(path.read_text())


def resume(run_id: str, *, runs_dir: Path | None = None) -> Run:
    """The paused run `run_id`, rebuilt with the options it started with; see `Run.pending`."""
    options = load_options(run_id, runs_dir)
    return reopen_run(run_id, runs_dir=runs_dir, **options.graph_kwargs())
