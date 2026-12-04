"""Scenario variants (PLAN §5.2): the same agent on changed inputs, insurer behaviour or query.

Each `scenarios/<name>.json` names an insurer fault scenario and optional edits to the recorded
readings or the requested outputs. Runs replay the recorded LLM replies, so they are offline
and repeatable; every check, route and calculation is the real one.
"""

import json
from pathlib import Path
from typing import Any

from pydantic import Field

from duco.config import REPO_ROOT
from duco.schemas import Contract, Framework, Intent

SCENARIOS_DIR = REPO_ROOT / "scenarios"


class Variant(Contract):
    name: str
    description: str
    insurer: str = "main"
    """An insurer fault scenario from duco.insurers.faults.SCENARIOS."""
    edits: dict[str, dict[str, Any]] = Field(default_factory=dict)
    """doc_id → changes to its recorded reading (see duco.graph.replay.reading)."""
    intents: list[Intent] | None = None
    """Replaces the outputs the transcript asks for."""
    framework: Framework = Framework.IRDAI
    """naic_comparator settles under the labelled US comparator instead of IRDAI."""
    non_duplication: list[str] = Field(default_factory=list)
    """US comparator only: policies assumed to coordinate as non-duplication secondaries."""


def load(name: str, root: Path = SCENARIOS_DIR) -> Variant:
    path = root / f"{name}.json"
    if not path.exists():
        raise KeyError(f"unknown scenario {name!r}; known: {names(root)}")
    return Variant.model_validate({"name": name, **json.loads(path.read_text())})


def names(root: Path = SCENARIOS_DIR) -> list[str]:
    return sorted(p.stem for p in root.glob("*.json"))


def run_kwargs(variant: Variant) -> dict[str, Any]:
    """`start_run` arguments for this variant: replayed readers, no live clinical review."""
    from duco.cob.settlement import Rules
    from duco.graph import replay

    return {
        "scenario": variant.insurer,
        "services": replay.services(edits=variant.edits, intents=variant.intents),
        "reviewer": None,
        "rules": Rules(variant.framework, frozenset(variant.non_duplication)),
    }
