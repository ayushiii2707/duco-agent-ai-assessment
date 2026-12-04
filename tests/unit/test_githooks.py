"""The pre-push hook guards main and branch names, and lets release and archive tags through."""

import subprocess
from pathlib import Path

import pytest

HOOK = Path(__file__).parents[2] / ".githooks" / "pre-push"
SHA = "1" * 40
ZERO = "0" * 40


def push(remote_ref: str, local_ref: str = "refs/heads/x") -> subprocess.CompletedProcess:
    line = f"{local_ref} {SHA} {remote_ref} {ZERO}\n"
    return subprocess.run(["sh", str(HOOK)], input=line, capture_output=True, text=True)


@pytest.mark.parametrize(
    "ref",
    [
        "refs/heads/feature/intake-agent",
        "refs/heads/fix/pre-push-tags",
        "refs/tags/v1.0.0",
        "refs/tags/archive/feature/intake-agent",
        "refs/tags/archive/backup/preauth-letters-pre-split",
    ],
)
def test_allowed(ref):
    assert push(ref).returncode == 0


@pytest.mark.parametrize(
    ("ref", "message"),
    [
        ("refs/heads/main", "Pushing to main is not allowed"),
        ("refs/heads/wip", "must be named <type>/<kebab-name>"),
        ("refs/heads/feature/Upper", "must be named <type>/<kebab-name>"),
        ("refs/tags/1.0", "must be a release (vX.Y.Z)"),
        ("refs/tags/latest", "must be a release (vX.Y.Z)"),
    ],
)
def test_refused(ref, message):
    result = push(ref)
    assert result.returncode == 1 and message in result.stderr


def test_deleting_main_is_refused():
    assert push("refs/heads/main", local_ref="(delete)").returncode == 1
