"""Per-policy settlement in IRDAI order and multi-claim strategy simulation.

One policy, one claim (PLAN §2.3):
    billed - non-payable - proportionate room-rent deduction
    → capped by a sub-limit or OPD limit            = admissible
    - deductible (min of per-person and family remaining)
    - co-pay % of what is left
    → capped by sum insured (floater) or OPD wallet = independent payable

The first payer pays its independent payable; the second pays min(balance, its
independent payable). Each policy credits only its own accumulators, for the amounts it
applied: the full deductible it applied and the sum insured it actually paid out, even as
a second payer. Claims settle in processing-date order, which is the deductible rollover.

The US comparator (`Rules`, labelled as such) changes only a second payer that is a
non-duplication plan: it pays its own benefit less what the first paid, never below zero.
"""

from dataclasses import dataclass
from datetime import timedelta
from decimal import Decimal

from duco.cob import accumulators as acc_ops
from duco.cob import orderings as ord_ops
from duco.cob.money import apply_percent, format_inr
from duco.schemas import (
    Accumulators,
    Adjudication,
    CareSetting,
    ClaimCase,
    Framework,
    OpdBenefit,
    Ordering,
    PolicySchedule,
    Position,
    SettlementStep,
    StrategyResult,
)

POSITIONS = [Position.FIRST, Position.SECOND]


@dataclass(frozen=True)
class Rules:
    """Which settlement rules apply. IRDAI binds; the NAIC comparator is labelled US-only."""

    framework: Framework = Framework.IRDAI
    non_duplication: frozenset[str] = frozenset()
    """US comparator only: policies that coordinate as non-duplication secondaries (assumed)."""

    @property
    def comparator(self) -> bool:
        return self.framework is Framework.NAIC_COMPARATOR


IRDAI = Rules()


def _opd_benefit(case: ClaimCase, schedule: PolicySchedule, cpts: set[str]) -> OpdBenefit | None:
    return next((b for b in schedule.opd_benefits if cpts & set(b.cpt_codes)), None)


def _room_rent_deduction(case: ClaimCase, schedule: PolicySchedule, base: int) -> int:
    """Proportionate deduction when the room costs more per day than the policy's cap."""
    rate, cap = case.room_rent_per_day_paise, schedule.room_rent_cap
    if case.setting != CareSetting.INPATIENT or rate is None or cap is None:
        return 0
    if rate <= cap.per_day_paise:
        return 0
    excess_percent = Decimal(rate - cap.per_day_paise) * 100 / Decimal(rate)
    return apply_percent(base, excess_percent)


def settle_policy(
    case: ClaimCase,
    schedule: PolicySchedule,
    accumulators: Accumulators,
    position: Position,
    balance_paise: int,
    *,
    non_duplication_after_paise: int | None = None,
) -> tuple[SettlementStep, Accumulators]:
    """Settle one claim under one policy; returns the step and the updated accumulators.

    `non_duplication_after_paise` (US comparator only) is what the first payer paid: this
    policy then pays its own benefit less that amount, never below zero.
    """
    if schedule.membership_for(case.patient_id) is None:
        raise ValueError(f"{case.patient_id} is not a member of {schedule.policy_id}")
    if not schedule.floater:
        raise ValueError(f"{schedule.policy_id}: individual sum insured is not modelled")

    person = case.patient_id
    reasons: list[str] = []
    billed = case.total_paise
    payable_lines = [li for li in case.line_items if not li.non_payable]
    cpts = {li.cpt for li in payable_lines if li.cpt}

    non_payable = sum(li.amount_paise for li in case.line_items if li.non_payable)
    if non_payable:
        reasons.append(f"Non-payable items {format_inr(non_payable)} excluded")
    base = billed - non_payable

    room_deduction = _room_rent_deduction(case, schedule, base)
    if room_deduction:
        reasons.append(
            f"Room rent {format_inr(case.room_rent_per_day_paise or 0)}/day exceeds the "
            f"{format_inr(schedule.room_rent_cap.per_day_paise)}/day cap: proportionate "
            f"deduction {format_inr(room_deduction)}"
        )
    base -= room_deduction

    limit_key: str | None = None
    benefit_usage: dict[str, int] = {}
    wallet: OpdBenefit | None = None
    deductible_applies = copay_applies = True
    admissible = base

    if case.setting == CareSetting.OPD:
        benefit = _opd_benefit(case, schedule, cpts)
        if benefit is None:
            admissible = 0
            deductible_applies = copay_applies = False
            reasons.append("No OPD cover for these services under this policy")
        else:
            deductible_applies, copay_applies = benefit.deductible_applies, benefit.copay_applies
            if benefit.draws_from_sum_insured:
                left = acc_ops.limit_remaining(
                    accumulators, benefit.key, benefit.basis, benefit.limit_paise, person
                )
                if left < admissible:
                    admissible, limit_key = left, benefit.key
                    reasons.append(
                        f"{benefit.description} limit caps admissible at {format_inr(left)}"
                    )
                key = acc_ops.usage_key(benefit.key, benefit.basis, person)
                if key:
                    benefit_usage[key] = admissible
            else:
                wallet = benefit
                if not (deductible_applies or copay_applies):
                    reasons.append("OPD wallet has no deductible or co-pay")
    else:
        for sub in schedule.sub_limits:
            if not cpts & set(sub.cpt_codes):
                continue
            left = acc_ops.limit_remaining(
                accumulators, sub.key, sub.basis, sub.limit_paise, person
            )
            if left < admissible:
                admissible, limit_key = left, sub.key
                reasons.append(f"{sub.description} sub-limit caps admissible at {format_inr(left)}")
            key = acc_ops.usage_key(sub.key, sub.basis, person)
            if key:
                benefit_usage[key] = admissible
        if limit_key is None:
            reasons.append("No sub-limit applies")

    deductible = 0
    if deductible_applies:
        deductible = min(admissible, acc_ops.deductible_remaining(schedule, accumulators, person))
        if schedule.deductible is not None:
            reasons.append(
                f"Deductible {format_inr(deductible)} (per-person and family deductible "
                f"remaining for {person})"
            )
    after_deductible = admissible - deductible

    copay = apply_percent(after_deductible, schedule.copay_percent) if copay_applies else 0
    if copay_applies:
        reasons.append(
            f"{schedule.copay_percent}% co-pay on {format_inr(after_deductible)} = "
            f"{format_inr(copay)}"
        )
    before_cap = after_deductible - copay

    if wallet is not None:
        wallet_key = acc_ops.usage_key(wallet.key, wallet.basis, person)
        room = acc_ops.limit_remaining(
            accumulators, wallet.key, wallet.basis, wallet.limit_paise, person
        )
        cap_label = "OPD wallet remaining"
    else:
        room = acc_ops.sum_insured_remaining(schedule, accumulators)
        cap_label = "sum insured remaining"
    cap_applied = max(before_cap - room, 0)
    if cap_applied:
        reasons.append(f"Capped by {cap_label} {format_inr(room)}")
    payable = before_cap - cap_applied

    paid = min(balance_paise, payable)
    if non_duplication_after_paise is not None:
        paid = max(0, min(balance_paise, payable - non_duplication_after_paise))
        reasons.append(
            f"US comparator: as a non-duplication secondary, pays its own benefit "
            f"{format_inr(payable)} less the {format_inr(non_duplication_after_paise)} the first "
            f"plan paid = {format_inr(paid)} (assumed plan design)"
        )
    filed = balance_paise > 0
    cashless = filed and position == Position.FIRST and ord_ops.cashless_possible(case, schedule)

    filing_deadline = None
    if not filed:
        reasons.append("Nothing left to claim: not filed with this policy")
    elif cashless:
        reasons.append(f"Hospital is in {schedule.policy_id}'s network: cashless")
    else:
        if case.setting == CareSetting.INPATIENT:
            reasons.append(f"Not cashless with {schedule.policy_id}: reimbursement")
        if case.service_dates:
            days = schedule.claim_filing.reimbursement_filing_days
            filing_deadline = max(case.service_dates) + timedelta(days=days)
            reasons.append(
                f"Reimbursement: file within {days} days of the last date of service "
                "(assumed policy term)"
            )

    step = SettlementStep(
        policy_id=schedule.policy_id,
        position=position,
        billed_paise=billed,
        non_payable_paise=non_payable,
        room_rent_deduction_paise=room_deduction,
        limit_key=limit_key,
        admissible_paise=admissible,
        deductible_applied_paise=deductible,
        copay_paise=copay,
        cap_applied_paise=cap_applied,
        independent_payable_paise=payable,
        balance_before_paise=balance_paise,
        paid_paise=paid,
        cashless=cashless,
        filing_deadline=filing_deadline,
        reasons=reasons,
    )
    if not filed:
        return step, accumulators

    if wallet is not None and wallet_key:
        benefit_usage[wallet_key] = paid
    updated = acc_ops.credit(
        accumulators,
        person_id=person,
        deductible_paise=deductible,
        sum_insured_paise=0 if wallet is not None else paid,
        benefits=benefit_usage,
    )
    return step, updated


def adjudicate(
    case: ClaimCase,
    schedules: dict[str, PolicySchedule],
    ordering: Ordering,
    accumulators: dict[str, Accumulators],
    rules: Rules = IRDAI,
) -> Adjudication:
    """Settle one claim under one ordering, starting from `accumulators`."""
    sequence = ordering.sequence
    unknown = [pid for pid in sequence if pid not in schedules]
    if unknown:
        raise ValueError(f"unknown policy in ordering for {case.claim_id}: {unknown}")
    if not 1 <= len(sequence) <= len(POSITIONS) or len(set(sequence)) != len(sequence):
        raise ValueError(f"ordering for {case.claim_id} must name 1–2 distinct policies")

    after = dict(accumulators)
    steps = []
    balance = case.total_paise
    for position, policy_id in zip(POSITIONS, sequence, strict=False):
        non_dup = (
            steps[0].paid_paise
            if rules.comparator and steps and policy_id in rules.non_duplication
            else None
        )
        step, after[policy_id] = settle_policy(
            case,
            schedules[policy_id],
            after[policy_id],
            position,
            balance,
            non_duplication_after_paise=non_dup,
        )
        steps.append(step)
        balance -= step.paid_paise

    total_paid = sum(step.paid_paise for step in steps)
    first = steps[0]
    upfront = case.total_paise - first.paid_paise if first.cashless else case.total_paise
    return Adjudication(
        claim_id=case.claim_id,
        ordering=ordering,
        billed_paise=case.total_paise,
        steps=steps,
        total_paid_paise=total_paid,
        member_oop_paise=case.total_paise - total_paid,
        upfront_cash_paise=upfront,
        accumulators_after=after,
    )


def run_strategy(
    cases: list[ClaimCase],
    schedules: dict[str, PolicySchedule],
    sequences: dict[str, list[str]],
    accumulators: dict[str, Accumulators] | None = None,
    rules: Rules = IRDAI,
) -> StrategyResult:
    """Settle every claim in processing-date order, carrying accumulators forward.

    `sequences` maps claim_id to its payer policy_ids, first payer first. Starting
    accumulators default to an untouched policy year.
    """
    missing = [c.claim_id for c in cases if c.claim_id not in sequences]
    if missing:
        raise ValueError(f"no payer sequence for {missing}")

    current = dict(accumulators or acc_ops.start_of_year(schedules))
    for policy_id in schedules:
        current.setdefault(policy_id, Accumulators(policy_id=policy_id))

    orderings, adjudications = [], []
    for case in sorted(cases, key=lambda c: (c.processing_date, c.claim_id)):
        sequence = sequences[case.claim_id]
        ordering = Ordering(
            claim_id=case.claim_id,
            sequence=sequence,
            framework=rules.framework,
            label=ord_ops.label(case, schedules, sequence, rules.framework)
            if sequence[0] in schedules
            else "",
        )
        adjudication = adjudicate(case, schedules, ordering, current, rules)
        current = dict(adjudication.accumulators_after)
        orderings.append(ordering)
        adjudications.append(adjudication)

    return StrategyResult(
        strategy_id=ord_ops.strategy_id(orderings),
        orderings=orderings,
        adjudications=adjudications,
        total_oop_paise=sum(a.member_oop_paise for a in adjudications),
        upfront_cash_paise=sum(a.upfront_cash_paise for a in adjudications),
        remaining_si_paise={
            pid: acc_ops.sum_insured_remaining(s, current[pid]) for pid, s in schedules.items()
        },
    )
