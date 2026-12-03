from duco.config import REPO_ROOT, Settings


def test_defaults_point_inside_the_repo(monkeypatch):
    monkeypatch.delenv("DUCO_MODEL", raising=False)
    settings = Settings(_env_file=None)
    assert settings.model == "claude-sonnet-5-5"
    assert settings.runs_dir == REPO_ROOT / "runs"


def test_env_overrides_model(monkeypatch):
    monkeypatch.setenv("DUCO_MODEL", "claude-haiku-5-5")
    assert Settings(_env_file=None).model == "claude-haiku-5-5"
