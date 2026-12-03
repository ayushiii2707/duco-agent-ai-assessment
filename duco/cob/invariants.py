"""Invariants every adjudication must satisfy (ADR-0003, .claude/rules/engineering.md).

The checker returns issues instead of raising, so a failure is a routable graph event
for the validate_math node rather than a crash.
"""

from duco.schemas import (
    Accumulators,
    Adjudication,
    PolicySchedule,
    Position,
    StrategyResult,
    ValidationIssue,
)

NODE = "validate_math"


def _issue(adj: Adjudication, check: str, message: str, hint: str) -> ValidationIssue:
    return ValidationIssue(node=NODE, check=check, message=f"{adj.claim_id}: {message}", hint=hint)


def _decreased(before: Accumulators, after: Accumulators) -> list[str]:
    fields = []
    if after.sum_insured_used_paise < before.sum_insured_used_paise:
        fields.append("sum_insured_used")
    if after.family_deductible_met_paise < before.family_deductible_met_paise:
        fields.append("family_deductible_met")
    for name, old, new in (
        ("deductible_met", before.deductible_met_paise, after.deductible_met_paise),
        ("benefit_used", before.benefit_used_paise, after.benefit_used_paise),
    ):
        fields += [f"{name}[{k}]" for k, v in old.items() if new.get(k, 0) < v]
    return fields


def _exceeded(schedule: PolicySchedule, acc: Accumulators) -> list[str]:
    over = []
    if acc.sum_insured_used_paise > schedule.sum_insured_paise:
        over.append("sum insured")
    if schedule.deductible is not None:
        per_person = schedule.deductible.per_person_paise
        over += [
            f"deductible for {p}" for p, v in acc.deductible_met_paise.items() if v > per_person
        ]
        family_max = schedule.deductible.family_max_paise
        if family_max is not None and acc.family_deductible_met_paise > family_max:
            over.append("family deductible")
    limits = {b.key: b.limit_paise for b in [*schedule.opd_benefits, *schedule.sub_limits]}
    for key, used in acc.benefit_used_paise.items():
        limit = limits.get(key.split(":", 1)[0])
        if limit is not None and used > limit:
            over.append(key)
    return over


def check_adjudication(
    adj: Adjudication,
    schedules: dict[str, PolicySchedule],
    before: dict[str, Accumulators],
) -> list[ValidationIssue]:
    """Every violated invariant for one adjudication, given the accumulators it started from."""
    issues = []
    paid = sum(s.paid_paise for s in adj.steps)
    if paid + adj.member_oop_paise != adj.billed_paise or adj.total_paid_paise != paid:
        issues.append(
            _issue(
                adj,
                "payments_plus_oop_equal_billed",
                f"payments {paid} + out-of-pocket {adj.member_oop_paise} "
                f"!= billed {adj.billed_paise}",
                "Re-run the settlement; out-of-pocket must be billed minus every payer's payment.",
            )
        )
    for step in adj.steps:
        arithmetic = (
            step.admissible_paise
            - step.deductible_applied_paise
            - step.copay_paise
            - step.cap_applied_paise
        )
        if arithmetic != step.independent_payable_paise:
            issues.append(
                _issue(
                    adj,
                    "step_arithmetic",
                    f"{step.policy_id}: admissible - deductible - co-pay - cap = {arithmetic}, "
                    f"but independent payable is {step.independent_payable_paise}",
                    "Apply PLAN §2.3 in order: admissible, deductible, co-pay, cap.",
                )
            )
        if step.paid_paise > step.independent_payable_paise:
            issues.append(
                _issue(
                    adj,
                    "payer_within_own_benefit",
                    f"{step.policy_id} pays {step.paid_paise}, above its independent payable "
                    f"{step.independent_payable_paise}",
                    "A payer never pays more than it would on its own.",
                )
            )
        if step.position == Position.SECOND and step.paid_paise > step.balance_before_paise:
            issues.append(
                _issue(
                    adj,
                    "second_payer_within_balance",
                    f"{step.policy_id} pays {step.paid_paise}, above the unpaid balance "
                    f"{step.balance_before_paise}",
                    "The second payer pays min(balance, its independent payable).",
                )
            )
    if adj.member_oop_paise < 0 or adj.upfront_cash_paise < 0:
        issues.append(
            _issue(
                adj,
                "no_negative_amounts",
                "negative out-of-pocket or upfront cash",
                "Recovery can never exceed the expense (indemnity).",
            )
        )
    for policy_id, after in adj.accumulators_after.items():
        prior = before.get(policy_id, Accumulators(policy_id=policy_id))
        if decreased := _decreased(prior, after):
            issues.append(
                _issue(
                    adj,
                    "accumulators_never_decrease",
                    f"{policy_id} accumulators went down: {', '.join(decreased)}",
                    "Credit accumulators by adding the amounts applied; never reset them.",
                )
            )
        if policy_id in schedules and (over := _exceeded(schedules[policy_id], after)):
            issues.append(
                _issue(
                    adj,
                    "caps_never_exceeded",
                    f"{policy_id} exceeded: {', '.join(over)}",
                    "Cap admissible by remaining limits and payable by remaining sum insured.",
                )
            )
    return issues


def check_strategy(
    strategy: StrategyResult,
    schedules: dict[str, PolicySchedule],
    start: dict[str, Accumulators],
) -> list[ValidationIssue]:
    """Check every adjudication in order, each against the accumulators before it."""
    issues, before = [], start
    for adj in strategy.adjudications:
        issues += check_adjudication(adj, schedules, before)
        before = adj.accumulators_after
    oop = sum(a.member_oop_paise for a in strategy.adjudications)
    if strategy.total_oop_paise != oop and strategy.adjudications:
        issues.append(
            _issue(
                strategy.adjudications[0],
                "payments_plus_oop_equal_billed",
                f"strategy out-of-pocket {strategy.total_oop_paise} != sum of claims {oop}",
                "Total out-of-pocket is the sum over claims.",
            )
        )
    return issues
