from duco.__main__ import _review_answer, main
from duco.graph.build import Services


def test_cli_prints_the_plan_summary(tmp_path, capsys):
    assert main(["run", "--run-id", "cli", "--runs-dir", str(tmp_path), "--no-png"]) == 0
    out = capsys.readouterr().out
    for text in ("₹6,000", "₹49,500", "₹4,50,000", "₹4,00,500", "₹90,500", "₹2,29,000"):
        assert text in out
    assert (tmp_path / "cli" / "trace.jsonl").exists()
    # Not at a terminal and not told to approve: the run waits at the gate.
    assert "Waiting for approval: nothing was sent." in out
    assert "3. CLM-SURG-AARAV → PLAN-A (preauthorization, first payer): engine expects" in out


def test_cli_approve_sends_the_filing_plan(tmp_path, capsys):
    args = ["run", "--run-id", "ok", "--runs-dir", str(tmp_path), "--no-png", "--approve"]
    assert main(args) == 0
    out = capsys.readouterr().out
    assert "Waiting for approval" not in out
    assert "auto-approve (--approve) approved" in (tmp_path / "ok" / "trace.jsonl").read_text()


def test_cli_asks_at_a_terminal(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda prompt: "n")
    assert main(["run", "--run-id", "ask", "--runs-dir", str(tmp_path), "--no-png"]) == 0
    out = capsys.readouterr().out
    assert "1. CLM-PT-PRIYA → PLAN-A (claim, first payer): engine expects ₹9,000" in out
    assert "person at the command line declined" in (tmp_path / "ask" / "trace.jsonl").read_text()


def test_cli_runs_an_insurer_scenario(tmp_path, capsys):
    args = [
        "run",
        "--run-id",
        "outage",
        "--runs-dir",
        str(tmp_path),
        "--scenario",
        "insurer_outage",
    ]
    assert main(args) == 0
    trace = (tmp_path / "outage" / "trace.jsonl").read_text()
    assert "human_review" in trace and "giving up" in trace


def test_cli_replay_runs_a_fresh_clone_with_no_key_or_cache(tmp_path, capsys, monkeypatch):
    # Undo the test-wide replay: these are the live readers a fresh clone would have.
    monkeypatch.setattr("duco.graph.build.default_services", Services)
    base = ["run", "--runs-dir", str(tmp_path), "--no-png", "--approve"]

    assert main([*base, "--run-id", "live"]) == 0
    assert "reader unavailable" in capsys.readouterr().out

    assert main([*base, "--run-id", "replay", "--replay"]) == 0
    out = capsys.readouterr().out
    assert "Needs human review" not in out
    assert "Family out-of-pocket: ₹6,000" in out and "₹79,500 paid upfront" in out
    trace = (tmp_path / "replay" / "trace.jsonl").read_text()
    assert "replayed the recorded reading of surgeon_estimate" in trace
    assert "clinical review" not in trace.lower()


def test_cli_runs_a_scenario_variant(tmp_path, capsys):
    args = ["run", "--runs-dir", str(tmp_path), "--no-png", "--approve", "--run-id", "v"]
    assert main([*args, "--variant", "single_policy"]) == 0
    out = capsys.readouterr().out
    assert "Family out-of-pocket: ₹70,500" in out and "under every ordering" not in out
    assert "PLAN-B is not in force" in (tmp_path / "v" / "trace.jsonl").read_text()


def test_cli_leaves_human_review_paused_without_a_terminal(tmp_path, capsys):
    args = ["run", "--runs-dir", str(tmp_path), "--no-png", "--variant", "blurred_invoice"]
    # --approve answers the approval gate only, never human review.
    assert main([*args, "--approve"]) == 0
    out = capsys.readouterr().out
    assert 'stated_total_paise = ₹3,000  (read from: "₹30,000"' in out
    assert "Waiting for a person: nothing was settled or sent." in out


def test_review_shorthands_and_json_answers():
    assert _review_answer("Stop")["action"] == "stop"
    answer = _review_answer('{"action": "continue", "corrections": {"pt_invoice": {"x": "y"}}}')
    assert answer["corrections"] == {"pt_invoice": {"x": "y"}}
    assert answer["reviewer"] == "person at the command line"
    assert _review_answer("not sure") == "not sure"  # the node asks again
