"""Ranks strategies on out-of-pocket, upfront cash and remaining sum insured.

Ranking (cob-india skill), best first:
1. lowest family out-of-pocket;
2. lowest cash paid upfront (cashless only with an in-network first payer);
3. most sum insured left across policies for the rest of the year;
4. convention: more claims go to the patient's own policy first.
Under independent settlement out-of-pocket usually ties; the reasons say so rather than
inventing a saving.

Under the US comparator the order is not the family's to choose: NAIC §6D(1) fixes it, so
the strategy in that order ranks first and the others show what order would change.
"""

from itertools import product

from duco.cob.accumulators import start_of_year
from duco.cob.money import format_inr
from duco.cob.orderings import irdai_orderings, naic_first
from duco.cob.settlement import IRDAI, Rules, run_strategy
from duco.compliance.regulations import cite
from duco.schemas import (
    Accumulators,
    ClaimCase,
    PolicySchedule,
    Recommendation,
    StrategyResult,
)


def _own_policy_first(strategy: StrategyResult, cases: dict[str, ClaimCase], schedules) -> int:
    return sum(
        schedules[o.sequence[0]].policyholder_id == cases[o.claim_id].patient_id
        for o in strategy.orderings
    )


def _si_text(remaining: dict[str, int]) -> str:
    return ", ".join(f"{pid} {format_inr(v)}" for pid, v in sorted(remaining.items()))


def _rank_reasons(
    strategy: StrategyResult, all_strategies: list[StrategyResult], convention: int, claims: int
) -> list[str]:
    oops = {s.total_oop_paise for s in all_strategies}
    upfronts = {s.upfront_cash_paise for s in all_strategies}
    tie = " (ties with every ordering)" if len(oops) == 1 and len(all_strategies) > 1 else ""
    reasons = [f"Family out-of-pocket {format_inr(strategy.total_oop_paise)}{tie}"]

    cashless = [(a, a.steps[0]) for a in strategy.adjudications if a.steps and a.steps[0].cashless]
    upfront = f"Upfront cash {format_inr(strategy.upfront_cash_paise)} in total"
    if cashless:
        details = "; ".join(
            f"{a.claim_id} cashless with {step.policy_id}, {format_inr(a.upfront_cash_paise)} "
            "at discharge"
            for a, step in cashless
        )
        upfront += f": {details}"
    elif len(upfronts) > 1:
        upfront += ": no cashless settlement, so bills are paid first and reimbursed"
    reasons.append(upfront)

    reasons.append(
        f"Sum insured left for the rest of the year: {_si_text(strategy.remaining_si_paise)}"
    )
    reasons.append(
        f"{convention} of {claims} claims go to the patient's own policy first "
        "(convention, used only to break ties)"
    )
    return reasons


def _in_naic_order(strategy: StrategyResult, cases: dict[str, ClaimCase], schedules) -> int:
    return sum(
        naic_first(cases[o.claim_id], schedules) == o.sequence[0] for o in strategy.orderings
    )


def _comparator(
    top: StrategyResult, ranked: list[StrategyResult], rules: Rules
) -> tuple[str, list[str], list[str]]:
    """Headline, reasons and assumptions for the US comparator; never Indian law."""
    firsts = ", ".join(f"{o.sequence[0]} first for {o.claim_id}" for o in top.orderings)
    headline = (
        f"US comparator (not Indian law): NAIC order is {firsts}. The family would pay "
        f"{format_inr(top.total_oop_paise)}."
    )
    oops = sorted({s.total_oop_paise for s in ranked})
    reasons = [cite("NAIC-6D1")]
    if len(oops) > 1:
        reasons.append(
            f"Here the order changes out-of-pocket: from {format_inr(oops[0])} to "
            f"{format_inr(oops[-1])} across the orders simulated, because a non-duplication "
            "secondary pays only its own benefit less what the first plan paid."
        )
    reasons.append(
        "Under IRDAI the policyholder chooses the order and each insurer settles the balance "
        f"under its own terms: {cite('HI-18a')}."
    )
    assumptions = [
        "US comparator only: shown to contrast with the Indian rules, never used to settle.",
        "Non-duplication secondary (assumed plan design, not a NAIC rule): "
        + ", ".join(sorted(rules.non_duplication))
        + "; the other plan pays as a standard secondary.",
        "The birthday rule is for dependent children only and is never applied to spouses.",
    ]
    return headline, reasons, assumptions


def _recommendation(
    top: StrategyResult,
    ranked: list[StrategyResult],
    schedules: dict[str, PolicySchedule],
    rules: Rules = IRDAI,
) -> Recommendation:
    firsts = ", ".join(f"{o.sequence[0]} first for {o.claim_id}" for o in top.orderings)
    headline = (
        f"Use {firsts}. The family pays {format_inr(top.total_oop_paise)} in total, "
        f"with {format_inr(top.upfront_cash_paise)} paid upfront."
    )
    reasons = []
    if rules.comparator:
        headline, reasons, comparator_assumptions = _comparator(top, ranked, rules)
    elif len(ranked) == 1:
        reasons.append("Only one payer order is possible, so there is nothing to choose between.")
    elif len({s.total_oop_paise for s in ranked}) == 1:
        reasons.append(
            f"Total out-of-pocket is {format_inr(top.total_oop_paise)} under every ordering, "
            "because each insurer settles independently under its own terms. On the choice of "
            f"primary insurer and the balance: {cite('HI-18a')}."
        )
    for adj in top.adjudications:
        first = adj.steps[0]
        if first.cashless:
            worst = max(
                a.upfront_cash_paise
                for s in ranked
                for a in s.adjudications
                if a.claim_id == adj.claim_id
            )
            if worst <= adj.upfront_cash_paise:
                continue
            reasons.append(
                f"{first.policy_id} first makes {adj.claim_id} cashless at the network hospital: "
                f"{format_inr(adj.upfront_cash_paise)} at discharge instead of {format_inr(worst)}."
            )
    ties = [
        s
        for s in ranked
        if s.total_oop_paise == top.total_oop_paise
        and s.upfront_cash_paise == top.upfront_cash_paise
        and sum(s.remaining_si_paise.values()) == sum(top.remaining_si_paise.values())
    ]
    if len(ties) > 1:
        reasons.append(
            "Where orderings tie on every measure, the patient's own policy goes first by "
            "convention."
        )

    tradeoffs = []
    for policy_id, left in sorted(top.remaining_si_paise.items()):
        best = max(s.remaining_si_paise[policy_id] for s in ranked)
        if best > left:
            tradeoffs.append(
                f"{policy_id} keeps only {format_inr(left)} of its sum insured for the rest of "
                f"the policy year, versus {format_inr(best)} under another ordering."
            )

    assumptions = [
        "All policy terms are synthetic assumptions (docs/PLAN.md §3), not real products.",
        "Reimbursement filing windows and pre-admission intimation are assumed policy terms.",
        "Deductible rollover means carry-over of met deductible within the same policy year, "
        "in date-of-service order.",
    ]
    assumptions += sorted({s.assumption_note for s in schedules.values() if s.assumed})
    if rules.comparator:
        assumptions = comparator_assumptions + assumptions
    return Recommendation(
        strategy_id=top.strategy_id,
        headline=headline,
        reasons=reasons,
        tradeoffs=tradeoffs,
        assumptions=assumptions,
    )


def optimize(
    cases: list[ClaimCase],
    schedules: dict[str, PolicySchedule],
    accumulators: dict[str, Accumulators] | None = None,
    rules: Rules = IRDAI,
) -> tuple[list[StrategyResult], Recommendation]:
    """Simulate every legal ordering combination and rank them; rank 1 is recommended."""
    start = accumulators or start_of_year(schedules)
    per_claim = [irdai_orderings(case, schedules, rules.framework) for case in cases]
    if any(not options for options in per_claim):
        raise ValueError("a claim has no policy that covers the patient")

    by_claim = {case.claim_id: case for case in cases}
    simulated = [
        run_strategy(cases, schedules, {o.claim_id: o.sequence for o in combo}, start, rules)
        for combo in product(*per_claim)
    ]

    def key(strategy: StrategyResult):
        naic = -_in_naic_order(strategy, by_claim, schedules) if rules.comparator else 0
        return (
            naic,
            strategy.total_oop_paise,
            strategy.upfront_cash_paise,
            -sum(strategy.remaining_si_paise.values()),
            -_own_policy_first(strategy, by_claim, schedules),
            strategy.strategy_id,
        )

    ranked = []
    for rank, strategy in enumerate(sorted(simulated, key=key), start=1):
        convention = _own_policy_first(strategy, by_claim, schedules)
        ranked.append(
            strategy.model_copy(
                update={
                    "rank": rank,
                    "rank_reasons": _rank_reasons(strategy, simulated, convention, len(cases)),
                }
            )
        )
    return ranked, _recommendation(ranked[0], ranked, schedules, rules)
