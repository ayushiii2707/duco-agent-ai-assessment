import json

from duco.graph.trace import TraceWriter, note, read_trace, verify_chain
from duco.schemas import TraceEventType


def _write(tmp_path, n=3):
    path = tmp_path / "trace.jsonl"
    writer = TraceWriter("r1", path)
    for i in range(n):
        writer.emit(TraceEventType.NODE_ENTER, node=f"node{i}")
    return path


def test_events_are_sequenced_and_chained(tmp_path):
    path = _write(tmp_path)
    events = read_trace(path)
    assert [e.seq for e in events] == [0, 1, 2]
    assert events[0].prev_hash == ""
    assert events[1].prev_hash == events[0].hash
    assert verify_chain(path)


def test_tampering_breaks_the_chain(tmp_path):
    path = _write(tmp_path)
    lines = path.read_text().splitlines()
    event = json.loads(lines[1])
    event["node"] = "edited"
    lines[1] = json.dumps(event)
    path.write_text("\n".join(lines) + "\n")
    assert not verify_chain(path)


def test_dropping_a_line_breaks_the_chain(tmp_path):
    path = _write(tmp_path)
    lines = path.read_text().splitlines()
    path.write_text("\n".join([lines[0], lines[2]]) + "\n")
    assert not verify_chain(path)


def test_stamp_turns_a_node_note_into_a_chained_event(tmp_path):
    writer = TraceWriter("r1", tmp_path / "trace.jsonl")
    event = writer.stamp(note(TraceEventType.RETRY, "bad total", attempt=1), node="extract")
    assert (event.run_id, event.node, event.detail) == ("r1", "extract", {"attempt": 1})
