"""Deductible, sum insured, sub-limit and wallet accumulators.

Each policy credits only its own accumulators (no sharing across plans). Functions here
never mutate their input: crediting returns a new `Accumulators`.
"""

from duco.schemas import Accumulators, LimitBasis, PolicySchedule


def start_of_year(schedules: dict[str, PolicySchedule]) -> dict[str, Accumulators]:
    """Untouched accumulators for every policy, keyed by policy_id."""
    return {policy_id: Accumulators(policy_id=policy_id) for policy_id in schedules}


def usage_key(benefit_key: str, basis: LimitBasis, person_id: str) -> str | None:
    """Accumulator key for a yearly limit; None for a per-event limit, which carries nothing."""
    match basis:
        case LimitBasis.PER_PERSON_YEAR:
            return Accumulators.usage_key(benefit_key, person_id)
        case LimitBasis.PER_FAMILY_YEAR:
            return Accumulators.usage_key(benefit_key, None)
        case LimitBasis.PER_EVENT:
            return None


def limit_remaining(
    acc: Accumulators, benefit_key: str, basis: LimitBasis, limit: int, person_id: str
) -> int:
    key = usage_key(benefit_key, basis, person_id)
    used = acc.benefit_used_paise.get(key, 0) if key else 0
    return max(limit - used, 0)


def deductible_remaining(schedule: PolicySchedule, acc: Accumulators, person_id: str) -> int:
    """min(per-person remaining, family remaining) under this policy's own deductible."""
    if schedule.deductible is None:
        return 0
    person_left = schedule.deductible.per_person_paise - acc.deductible_met_paise.get(person_id, 0)
    remaining = max(person_left, 0)
    if schedule.deductible.family_max_paise is not None:
        family_left = schedule.deductible.family_max_paise - acc.family_deductible_met_paise
        remaining = min(remaining, max(family_left, 0))
    return remaining


def sum_insured_remaining(schedule: PolicySchedule, acc: Accumulators) -> int:
    return max(schedule.sum_insured_paise - acc.sum_insured_used_paise, 0)


def credit(
    acc: Accumulators,
    *,
    person_id: str,
    deductible_paise: int = 0,
    sum_insured_paise: int = 0,
    benefits: dict[str, int] | None = None,
) -> Accumulators:
    """A copy of `acc` with the amounts this settlement applied added on."""
    deductible_met = dict(acc.deductible_met_paise)
    if deductible_paise:
        deductible_met[person_id] = deductible_met.get(person_id, 0) + deductible_paise
    used = dict(acc.benefit_used_paise)
    for key, amount in (benefits or {}).items():
        if amount:
            used[key] = used.get(key, 0) + amount
    return acc.model_copy(
        update={
            "sum_insured_used_paise": acc.sum_insured_used_paise + sum_insured_paise,
            "deductible_met_paise": deductible_met,
            "family_deductible_met_paise": acc.family_deductible_met_paise + deductible_paise,
            "benefit_used_paise": used,
        }
    )
