"""Per-claim, per-ordering breakdown table."""

from duco.cob.money import format_inr
from duco.schemas import Adjudication, AgentState


def _orderings_by_claim(state: AgentState) -> dict[str, list[Adjudication]]:
    """One adjudication per distinct ordering of each claim, in processing order."""
    seen: dict[str, dict[tuple[str, ...], Adjudication]] = {}
    for strategy in state.strategies:
        for adj in strategy.adjudications:
            seen.setdefault(adj.claim_id, {}).setdefault(tuple(adj.ordering.sequence), adj)
    return {claim_id: list(by_order.values()) for claim_id, by_order in seen.items()}


def _si_left(state: AgentState, adj: Adjudication) -> str:
    parts = []
    for policy_id, coverage in sorted(state.coverage.items()):
        used = adj.accumulators_after[policy_id].sum_insured_used_paise
        parts.append(format_inr(coverage.schedule.sum_insured_paise - used))
    return " / ".join(parts)


def render_summary(state: AgentState) -> str:
    """Plain-text summary of every claim, ordering and the recommendation."""
    cases = {case.claim_id: case for case in state.cases}
    policies = " / ".join(sorted(state.coverage))
    header = (
        f"  {'Ordering':<46} {'1st pays':>11} {'2nd pays':>11} {'You pay':>9} "
        f"{'Upfront':>11}   SI left {policies}"
    )
    lines = [f"DuCO-Agent · run {state.run_id}", ""]
    for claim_id, adjudications in _orderings_by_claim(state).items():
        case = cases[claim_id]
        lines += [
            f"{case.description} ({claim_id}) · billed {format_inr(case.total_paise)}",
            header,
        ]
        for adj in adjudications:
            first, second = adj.steps
            lines.append(
                f"  {adj.ordering.label:<46} {format_inr(first.paid_paise):>11} "
                f"{format_inr(second.paid_paise):>11} {format_inr(adj.member_oop_paise):>9} "
                f"{format_inr(adj.upfront_cash_paise):>11}   {_si_left(state, adj)}"
            )
        lines.append("")

    totals = {s.total_oop_paise for s in state.strategies}
    if len(totals) == 1:
        lines.append(f"Family out-of-pocket: {format_inr(totals.pop())} under every ordering")
    rec = state.recommendation
    if rec:
        lines += ["", f"Recommendation: {rec.headline}"]
        lines += [f"  - {reason}" for reason in rec.reasons]
        lines += [f"  Trade-off: {t}" for t in rec.tradeoffs]
        lines += ["", "Assumptions:"] + [f"  - {a}" for a in rec.assumptions]
    if state.letters:
        lines += ["", "Pre-auth letters:"]
        lines += [f"  - {x.policy_id} / {x.claim_id}: {x.status}" for x in state.letters]
    if state.validation_errors:
        lines += ["", "Needs human review:"]
        lines += [f"  - {issue.message}" for issue in state.validation_errors]
    return "\n".join(lines)
