from duco.__main__ import main


def test_cli_prints_the_plan_summary(tmp_path, capsys):
    assert main(["run", "--run-id", "cli", "--runs-dir", str(tmp_path), "--no-png"]) == 0
    out = capsys.readouterr().out
    for text in ("₹6,000", "₹49,500", "₹4,50,000", "₹4,00,500", "₹90,500", "₹2,29,000"):
        assert text in out
    assert (tmp_path / "cli" / "trace.jsonl").exists()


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
