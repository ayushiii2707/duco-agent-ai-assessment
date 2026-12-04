"""Per-claim, per-ordering breakdown table."""

from jinja2 import Environment

from duco.cob.money import format_inr
from duco.outputs import palette
from duco.outputs.sankey import person_name, plan_label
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
    by_claim = _orderings_by_claim(state)
    width = max([46] + [len(a.ordering.label) for adjs in by_claim.values() for a in adjs])
    header = (
        f"  {'Ordering':<{width}} {'1st pays':>11} {'2nd pays':>11} {'You pay':>9} "
        f"{'Upfront':>11}   SI left {policies}"
    )
    lines = [f"DuCO-Agent · run {state.run_id}", ""]
    for claim_id, adjudications in by_claim.items():
        case = cases[claim_id]
        lines += [
            f"{case.description} ({claim_id}) · billed {format_inr(case.total_paise)}",
            header,
        ]
        for adj in adjudications:
            first = adj.steps[0]
            # A single policy in force has no second payer.
            second = format_inr(adj.steps[1].paid_paise) if len(adj.steps) > 1 else "-"
            lines.append(
                f"  {adj.ordering.label:<{width}} {format_inr(first.paid_paise):>11} "
                f"{second:>11} {format_inr(adj.member_oop_paise):>9} "
                f"{format_inr(adj.upfront_cash_paise):>11}   {_si_left(state, adj)}"
            )
        lines.append("")

    totals = {s.total_oop_paise for s in state.strategies}
    if len(totals) == 1:
        every = " under every ordering" if len(state.strategies) > 1 else ""
        lines.append(f"Family out-of-pocket: {format_inr(totals.pop())}{every}")
    elif totals:
        lines.append("Family out-of-pocket depends on the order:")
        lines += [
            f"  {format_inr(s.total_oop_paise):>9}  {s.strategy_id}" for s in state.strategies
        ]
    rec = state.recommendation
    if rec:
        lines += ["", f"Recommendation: {rec.headline}"]
        lines += [f"  - {reason}" for reason in rec.reasons]
        lines += [f"  Trade-off: {t}" for t in rec.tradeoffs]
        lines += ["", "Assumptions:"] + [f"  - {a}" for a in rec.assumptions]
    if state.letters:
        lines += ["", "Pre-auth letters:"]
        lines += [f"  - {x.policy_id} / {x.claim_id}: {x.status}" for x in state.letters]
    if state.submissions:
        lines += ["", "Filing with the insurers (date order):"]
        for s in state.submissions:
            got = f", insurer {format_inr(s.insurer_paid_paise)}" if s.insurer_paid_paise else ""
            ref = f", ref {s.reference}" if s.reference else ""
            lines.append(
                f"  - {s.claim_id} → {s.policy_id} ({s.use}, {s.position} payer): {s.status}; "
                f"engine {format_inr(s.expected_paid_paise)}{got}{ref}"
            )
    if state.validation_errors:
        lines += ["", "Needs human review:"]
        lines += [f"  - {issue.message}" for issue in state.validation_errors]
    return "\n".join(lines)


_HTML = """\
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Cost breakdown · run {{ run_id }}</title>
<style>
  body { font-family: {{ font }}; color: {{ text }}; background: {{ surface }};
         margin: 32px; max-width: 1100px; line-height: 1.45; }
  h1 { font-size: 22px; margin: 0 0 4px; }
  h2 { font-size: 16px; margin: 28px 0 8px; }
  .muted { color: {{ muted }}; }
  table { border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; }
  th, td { padding: 8px 10px; border-bottom: 1px solid {{ grid }}; text-align: right; }
  th:first-child, td:first-child { text-align: left; }
  th { font-weight: 600; color: {{ muted }}; font-size: 13px; }
  tr.recommended td { font-weight: 600; }
  .badge { font-size: 12px; border: 1px solid {{ text }}; border-radius: 4px;
           padding: 1px 6px; margin-left: 6px; font-weight: 500; }
  .swatch { display: inline-block; width: 10px; height: 10px; border-radius: 2px;
            margin-right: 6px; vertical-align: baseline; }
  .headline { font-size: 17px; font-weight: 600; margin: 20px 0 8px; }
  ul { margin: 4px 0 0; padding-left: 20px; }
</style>
</head>
<body>
<h1>Who pays what</h1>
<div class="muted">Run {{ run_id }} · amounts from the settlement engine, in rupees</div>
{% if recommendation %}
<p class="headline">{{ recommendation.headline }}</p>
<ul>{% for r in recommendation.reasons %}<li>{{ r }}</li>{% endfor %}</ul>
{% if recommendation.tradeoffs %}<h2>Trade-off</h2>
<ul>{% for t in recommendation.tradeoffs %}<li>{{ t }}</li>{% endfor %}</ul>{% endif %}
{% endif %}
{% for claim in claims %}
<h2>{{ claim.title }} <span class="muted">· billed {{ claim.billed }}</span></h2>
<table>
<tr><th>Ordering</th><th>First pays</th><th>Second pays</th><th>You pay</th>
<th>Paid upfront</th><th>Sum insured left {{ policies }}</th></tr>
{% for row in claim.rows %}
<tr{% if row.recommended %} class="recommended"{% endif %}>
<td>{{ row.label }}{% if row.recommended %}<span class="badge">Recommended</span>{% endif %}</td>
{% for payer in row.payers %}<td><span class="swatch" style="background:{{ payer.colour }}"></span>
{{ payer.name }} {{ payer.paid }}</td>{% endfor %}
<td>{{ row.oop }}</td><td>{{ row.upfront }}</td><td>{{ row.si_left }}</td></tr>
{% endfor %}
</table>
{% endfor %}
{% if totals_tie %}<p>Family out-of-pocket is <strong>{{ totals_tie }}</strong> under every
ordering, because each insurer settles independently under its own terms.</p>{% endif %}
{% if recommendation and recommendation.assumptions %}
<h2>Assumptions</h2>
<ul class="muted">{% for a in recommendation.assumptions %}<li>{{ a }}</li>{% endfor %}</ul>
{% endif %}
</body>
</html>
"""


def render_breakdown_html(state: AgentState) -> str:
    """The breakdown as a standalone HTML page: also the table view behind the charts."""
    cases = {case.claim_id: case for case in state.cases}
    colours = palette.payer_colours(set(state.coverage) or {"PLAN-A", "PLAN-B"})
    recommended: set[tuple[str, tuple[str, ...]]] = set()
    if state.recommendation:
        for strategy in state.strategies:
            if strategy.strategy_id == state.recommendation.strategy_id:
                recommended = {(o.claim_id, tuple(o.sequence)) for o in strategy.orderings}
    claims = []
    for claim_id, adjudications in _orderings_by_claim(state).items():
        case = cases.get(claim_id)
        who = person_name(state, case.patient_id) if case else claim_id
        rows = [
            {
                "label": adj.ordering.label or " → ".join(map(plan_label, adj.ordering.sequence)),
                "recommended": (claim_id, tuple(adj.ordering.sequence)) in recommended,
                "payers": [
                    {
                        "name": plan_label(step.policy_id),
                        "paid": format_inr(step.paid_paise),
                        "colour": colours.get(step.policy_id, palette.NEUTRAL),
                    }
                    for step in adj.steps
                ],
                "oop": format_inr(adj.member_oop_paise),
                "upfront": format_inr(adj.upfront_cash_paise),
                "si_left": _si_left(state, adj) if state.coverage else "",
            }
            for adj in adjudications
        ]
        title = f"{who}: {case.description}" if case else claim_id
        billed = format_inr(adjudications[0].billed_paise)
        claims.append({"title": title, "billed": billed, "rows": rows})
    totals = {s.total_oop_paise for s in state.strategies}
    env = Environment(autoescape=True, trim_blocks=True, lstrip_blocks=True)
    return env.from_string(_HTML).render(
        run_id=state.run_id,
        recommendation=state.recommendation,
        claims=claims,
        policies=" / ".join(plan_label(p) for p in sorted(state.coverage)),
        totals_tie=format_inr(totals.pop()) if len(totals) == 1 else None,
        font=palette.FONT,
        text=palette.TEXT,
        muted=palette.TEXT_SECONDARY,
        grid=palette.GRID,
        surface=palette.SURFACE,
    )
