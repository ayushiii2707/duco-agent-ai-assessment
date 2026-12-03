from duco.__main__ import main


def test_cli_prints_the_plan_summary(tmp_path, capsys):
    assert main(["run", "--run-id", "cli", "--runs-dir", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    for text in ("₹6,000", "₹49,500", "₹4,50,000", "₹4,00,500", "₹90,500", "₹2,29,000"):
        assert text in out
    assert (tmp_path / "cli" / "trace.jsonl").exists()
