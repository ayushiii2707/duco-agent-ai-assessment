"""Ranks strategies on out-of-pocket, upfront cash and remaining sum insured."""

from duco.schemas import (
    Accumulators,
    ClaimCase,
    PolicySchedule,
    Recommendation,
    StrategyResult,
)


def optimize(
    cases: list[ClaimCase],
    schedules: dict[str, PolicySchedule],
    accumulators: dict[str, Accumulators] | None = None,
) -> tuple[list[StrategyResult], Recommendation]:
    """Simulate every legal ordering combination and rank them; rank 1 is recommended."""
    raise NotImplementedError("ordering optimizer is not implemented yet")
