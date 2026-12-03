"""Mock insurer APIs and the plan schedules they serve."""

from pathlib import Path

from duco.schemas import PolicySchedule

PLANS_DIR = Path(__file__).parent / "plans"


def load_plan_schedules() -> dict[str, PolicySchedule]:
    """Every assumed policy schedule, keyed by policy_id."""
    schedules = (
        PolicySchedule.model_validate_json(path.read_text())
        for path in sorted(PLANS_DIR.glob("*.json"))
    )
    return {schedule.policy_id: schedule for schedule in schedules}
