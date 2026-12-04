"""The installed version, the CLI and pyproject.toml agree, so a release tag names one version."""

import tomllib
from pathlib import Path

import pytest

import duco
from duco.__main__ import main

PYPROJECT = Path(__file__).parents[2] / "pyproject.toml"


def test_the_package_reports_the_pyproject_version():
    declared = tomllib.loads(PYPROJECT.read_text())["project"]["version"]
    assert duco.__version__ == declared


def test_the_cli_prints_the_version(capsys):
    with pytest.raises(SystemExit) as done:
        main(["--version"])
    assert done.value.code == 0
    assert capsys.readouterr().out.strip() == f"duco {duco.__version__}"
