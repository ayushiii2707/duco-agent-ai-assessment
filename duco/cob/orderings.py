"""Enumeration of legal payer orderings per claim.

Under IRDAI (Master Circular 29.05.2024, Ch. I ¶18(a)) the policyholder chooses which
policy to claim first, so every permutation of the patient's policies is legal. The NAIC
order-of-benefit rules are a US comparator only: `naic_first` names the policy NAIC §6D(1)
would put first, and those orderings are labelled "US comparator".
"""

from itertools import permutations

from duco.schemas import (
    CareSetting,
    ClaimCase,
    Framework,
    NetworkStatus,
    Ordering,
    PolicySchedule,
)


def eligible_policies(case: ClaimCase, schedules: dict[str, PolicySchedule]) -> list[str]:
    """Policies that list the patient as a member, in policy_id order."""
    return sorted(pid for pid, s in schedules.items() if s.membership_for(case.patient_id))


def in_network(case: ClaimCase, schedule: PolicySchedule) -> bool:
    status = case.provider.network_status.get(schedule.policy_id, NetworkStatus.UNKNOWN)
    if status == NetworkStatus.UNKNOWN:
        return case.provider.provider_id in schedule.network_provider_ids
    return status == NetworkStatus.IN_NETWORK


def cashless_possible(case: ClaimCase, schedule: PolicySchedule) -> bool:
    """Cashless needs a planned/inpatient claim at a hospital in this policy's network."""
    return case.setting == CareSetting.INPATIENT and in_network(case, schedule)


def naic_first(case: ClaimCase, schedules: dict[str, PolicySchedule]) -> str | None:
    """US comparator, NAIC §6D(1): the plan covering the person other than as a dependent.

    None unless exactly one policy covers the patient as its policyholder. The §6D birthday
    rule is for dependent children only and is never applied to spouses, so it is not used.
    """
    own = [
        pid
        for pid in eligible_policies(case, schedules)
        if schedules[pid].policyholder_id == case.patient_id
    ]
    return own[0] if len(own) == 1 else None


def label(
    case: ClaimCase,
    schedules: dict[str, PolicySchedule],
    sequence: list[str],
    framework: Framework = Framework.IRDAI,
) -> str:
    first = schedules[sequence[0]]
    notes = []
    if framework is Framework.NAIC_COMPARATOR:
        notes.append(
            "US comparator: NAIC §6D(1) order"
            if naic_first(case, schedules) == first.policy_id
            else "US comparator: not the NAIC order"
        )
    if first.policyholder_id == case.patient_id:
        notes.append("patient's own policy")
    if cashless_possible(case, first):
        notes.append("cashless at network hospital")
    return f"{first.policy_id} first" + (f" ({', '.join(notes)})" if notes else "")


def irdai_orderings(
    case: ClaimCase,
    schedules: dict[str, PolicySchedule],
    framework: Framework = Framework.IRDAI,
) -> list[Ordering]:
    """Every order in which the patient may claim their policies; none if no policy covers them.

    Under the US comparator the same orders are simulated, so the effect of order shows;
    NAIC itself allows only the §6D one, and the labels say which that is.
    """
    policies = eligible_policies(case, schedules)
    if not policies:
        return []
    return [
        Ordering(
            claim_id=case.claim_id,
            sequence=list(sequence),
            framework=framework,
            label=label(case, schedules, list(sequence), framework),
        )
        for sequence in permutations(policies)
    ]


def strategy_id(orderings: list[Ordering]) -> str:
    """Stable id, e.g. "CLM-PT-PRIYA:PLAN-A-first__CLM-SURG-AARAV:PLAN-B-first"."""
    return "__".join(f"{o.claim_id}:{o.sequence[0]}-first" for o in orderings)
