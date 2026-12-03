"""Per-policy settlement in IRDAI order and multi-claim strategy simulation."""

from duco.schemas import Accumulators, ClaimCase, PolicySchedule, StrategyResult


def run_strategy(
    cases: list[ClaimCase],
    schedules: dict[str, PolicySchedule],
    sequences: dict[str, list[str]],
    accumulators: dict[str, Accumulators] | None = None,
) -> StrategyResult:
    """Settle every claim in processing-date order, carrying accumulators forward.

    `sequences` maps claim_id to its payer policy_ids, first payer first. Starting
    accumulators default to an untouched policy year.
    """
    raise NotImplementedError("COB settlement engine is not implemented yet")
