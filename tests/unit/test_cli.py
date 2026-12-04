from duco.__main__ import main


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
