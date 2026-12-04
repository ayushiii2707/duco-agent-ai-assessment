"""Mock insurer APIs and the plan schedules they serve."""

import json
from pathlib import Path

from duco.schemas import PolicySchedule, Provider

PLANS_DIR = Path(__file__).parent / "plans"
PROVIDERS_PATH = Path(__file__).parent / "providers.json"


def load_providers() -> list[Provider]:
    """The mock facility registry: every provider the insurers know, without network status."""
    data = json.loads(PROVIDERS_PATH.read_text())
    return [Provider.model_validate(p) for p in data["providers"]]


def load_plan_schedules() -> dict[str, PolicySchedule]:
    """Every assumed policy schedule, keyed by policy_id."""
    schedules = (
        PolicySchedule.model_validate_json(path.read_text())
        for path in sorted(PLANS_DIR.glob("*.json"))
    )
    return {schedule.policy_id: schedule for schedule in schedules}
