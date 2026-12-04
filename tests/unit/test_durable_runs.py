"""A paused run is resumed from its checkpoints by a fresh graph, as another process would."""

import gc
import json

import pytest

from duco import runs
from duco.__main__ import main
from duco.graph.build import approve_all
from duco.graph.trace import TraceWriter, read_trace, verify_chain
from duco.schemas import TraceEventType

MAIN = runs.RunOptions(replay=True, png=False)


def _seqs_run_on(trace_path) -> bool:
    events = read_trace(trace_path)
    return [e.seq for e in events] == list(range(len(events)))


def _fresh(run_id, runs_dir):
    """Drop every in-memory object of the first run: only the files on disk remain."""
    gc.collect()
    return runs.resume(run_id, runs_dir=runs_dir)


def test_a_run_paused_at_approval_resumes_from_disk(tmp_path):
    first = runs.start(MAIN, run_id="r1", runs_dir=tmp_path)
    [ask] = first.pending
    assert ask["kind"] == "approval"
    assert (tmp_path / "r1" / "checkpoints.sqlite").exists()
    assert runs.load_options("r1", tmp_path) == MAIN
    del first

    later = _fresh("r1", tmp_path)
    assert later.pending == [ask]
    later.resume(approve_all(ask))
    assert later.pending == []
    state = later.state
    assert state.approval.approved and {s.total_oop_paise for s in state.strategies} == {600000}
    trace = later.trace_path
    assert verify_chain(trace) and _seqs_run_on(trace)
    resumed = [e for e in read_trace(trace) if e.event is TraceEventType.RESUME]
    assert resumed and "approved" in resumed[0].reason


def test_human_review_resumes_the_same_way(tmp_path):
    runs.start(runs.RunOptions(variant="blurred_invoice", png=False), run_id="b", runs_dir=tmp_path)
    later = _fresh("b", tmp_path)
    [ask] = later.pending
    assert ask["kind"] == "human_review" and ask["escalated_from"] == "extract"
    later.resume({"action": "stop", "reviewer": "Priya Sen"})
    assert later.pending == [] and not later.state.strategies
    assert verify_chain(later.trace_path) and _seqs_run_on(later.trace_path)


def test_resuming_an_unknown_run_says_so(tmp_path):
    with pytest.raises(FileNotFoundError):
        runs.resume("nope", runs_dir=tmp_path)


def test_the_trace_writer_continues_an_existing_chain(tmp_path):
    path = tmp_path / "trace.jsonl"
    TraceWriter("r", path).emit(TraceEventType.NODE_ENTER, node="a")
    TraceWriter("r", path).emit(TraceEventType.NODE_EXIT, node="a")
    assert [e.seq for e in read_trace(path)] == [0, 1] and verify_chain(path)


def test_cli_resume_answers_a_paused_run(tmp_path, capsys):
    base = ["--runs-dir", str(tmp_path)]
    assert main(["run", *base, "--run-id", "c", "--variant", "blurred_invoice", "--no-png"]) == 0
    assert "python -m duco resume c --answer" in capsys.readouterr().out
    fix = {"action": "continue", "corrections": {"pt_invoice": {"stated_total_paise": 3000000}}}
    assert main(["resume", "c", *base, "--answer", json.dumps(fix)]) == 0
    assert "python -m duco resume c --approve" in capsys.readouterr().out
    assert main(["resume", "c", *base, "--approve"]) == 0
    assert "Family out-of-pocket: ₹6,000" in capsys.readouterr().out
    assert main(["resume", "c", *base]) == 0
    assert "nothing to answer" in capsys.readouterr().out
    assert main(["resume", "missing", *base]) == 1
