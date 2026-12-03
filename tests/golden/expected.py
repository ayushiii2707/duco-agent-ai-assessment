"""Golden values from docs/PLAN.md §4, hand-computed from the §3 schedules.

Written in rupees with Indian grouping so they read like the plan, stored as paise.
If a policy term in §3 changes, recompute these by hand in the same PR.
"""

from dataclasses import dataclass
from datetime import date

PLAN_A, PLAN_B = "PLAN-A", "PLAN-B"
PT_CLAIM, SURGERY_CLAIM = "CLM-PT-PRIYA", "CLM-SURG-AARAV"


def rs(rupees: int) -> int:
    return rupees * 100


# Claim 1: Priya's physiotherapy (OPD, processed first)
PT_BILLED = rs(30_000)
PT_A_ADMISSIBLE = rs(20_000)
PT_A_DEDUCTIBLE = rs(10_000)
PT_A_PAYABLE = rs(9_000)
PT_B_PAYABLE = rs(15_000)
PT_INSURERS_PAY = rs(24_000)
PT_PRIYA_OOP = rs(6_000)
PT_FILING_DEADLINE = date(2026, 12, 20)

# Accumulators after claim 1 (the "rollover")
A_FAMILY_DEDUCTIBLE_LEFT_AFTER_PT = rs(5_000)
A_SI_LEFT_AFTER_PT = rs(4_91_000)
B_WALLET_LEFT_AFTER_PT = 0

# Claim 2: Aarav's surgery (planned inpatient)
SURGERY_BILLED = rs(4_50_000)
SURGERY_A_DEDUCTIBLE = rs(5_000)
SURGERY_A_PAYABLE = rs(4_00_500)
SURGERY_B_ADMISSIBLE = rs(2_50_000)
SURGERY_B_DEDUCTIBLE = rs(15_000)
SURGERY_B_PAYABLE = rs(1_88_000)


@dataclass(frozen=True)
class SurgeryRow:
    first: str
    first_pays: int
    second_pays: int
    aarav_oop: int
    paid_at_discharge: int
    remaining_si: dict[str, int]


SURGERY_ORDERINGS = {
    PLAN_A: SurgeryRow(
        first=PLAN_A,
        first_pays=rs(4_00_500),
        second_pays=rs(49_500),
        aarav_oop=0,
        paid_at_discharge=rs(49_500),
        remaining_si={PLAN_A: rs(90_500), PLAN_B: rs(2_50_500)},
    ),
    PLAN_B: SurgeryRow(
        first=PLAN_B,
        first_pays=rs(1_88_000),
        second_pays=rs(2_62_000),
        aarav_oop=0,
        paid_at_discharge=rs(4_50_000),
        remaining_si={PLAN_A: rs(2_29_000), PLAN_B: rs(1_12_000)},
    ),
}

FAMILY_OOP = rs(6_000)
RECOMMENDED = {PT_CLAIM: PLAN_A, SURGERY_CLAIM: PLAN_A}
