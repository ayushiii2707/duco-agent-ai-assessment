"""Plotly Sankey of the cost flow and the 'you pay' bar, for one strategy.

Both are drawn from the engine's adjudications only: every amount is integer paise from
`duco.cob`, formatted with Indian grouping, and printed in the labels so it survives PNG
export. A claim whose payments and out-of-pocket do not add up to the bill is refused
rather than drawn.
"""

import re
from dataclasses import dataclass, field

import plotly.graph_objects as go

from duco.cob.money import format_inr
from duco.outputs import palette
from duco.schemas import Adjudication, AgentState, CareSetting, StrategyResult

SETTING_LABEL = {CareSetting.OPD: "outpatient bill", CareSetting.INPATIENT: "hospital bill"}
MEMBER_NODE = "member"


@dataclass(frozen=True)
class Flow:
    source: str
    target: str
    paise: int
    note: str


@dataclass
class CostFlow:
    strategy_id: str
    nodes: dict[str, tuple[str, str]] = field(default_factory=dict)
    """Node key -> (label, colour), in drawing order: bills, then payers, then the family."""
    flows: list[Flow] = field(default_factory=list)
    billed_paise: int = 0
    member_paise: int = 0


@dataclass(frozen=True)
class YouPayRow:
    label: str
    upfront_paise: int
    """Paid at the clinic or at discharge, before any reimbursement."""
    final_paise: int
    """Still the family's after every insurer has paid."""
    cashless_paise: int
    """Settled directly with the hospital; never leaves the family's pocket."""

    @property
    def reimbursed_paise(self) -> int:
        return self.upfront_paise - self.final_paise


def chosen_strategy(state: AgentState, strategy_id: str | None = None) -> StrategyResult:
    """The named strategy, else the recommended one, else the best-ranked."""
    if not state.strategies:
        raise ValueError("no strategies to draw")
    wanted = strategy_id or (state.recommendation.strategy_id if state.recommendation else None)
    if wanted:
        for strategy in state.strategies:
            if strategy.strategy_id == wanted:
                return strategy
        raise ValueError(f"unknown strategy {wanted}")
    return min(state.strategies, key=lambda s: (s.rank is None, s.rank or 0))


def plan_label(policy_id: str) -> str:
    match = re.fullmatch(r"PLAN-(\w+)", policy_id)
    return f"Plan {match.group(1)}" if match else policy_id


def person_name(state: AgentState, person_id: str) -> str:
    for person in state.people:
        if person.person_id == person_id:
            return person.full_name
    return person_id.replace("-", " ").title()


def _check_balances(adj: Adjudication) -> None:
    paid = sum(step.paid_paise for step in adj.steps)
    if paid + adj.member_oop_paise != adj.billed_paise:
        raise ValueError(
            f"{adj.claim_id}: payers {format_inr(paid)} + family "
            f"{format_inr(adj.member_oop_paise)} != billed {format_inr(adj.billed_paise)}"
        )


def cost_flow(state: AgentState, strategy_id: str | None = None) -> CostFlow:
    strategy = chosen_strategy(state, strategy_id)
    cases = {case.claim_id: case for case in state.cases}
    colours = palette.payer_colours({s.policy_id for a in strategy.adjudications for s in a.steps})
    flow = CostFlow(strategy.strategy_id)
    payer_totals: dict[str, int] = dict.fromkeys(sorted(colours), 0)

    for adj in strategy.adjudications:
        _check_balances(adj)
        case = cases.get(adj.claim_id)
        who = person_name(state, case.patient_id) if case else adj.claim_id
        what = SETTING_LABEL.get(case.setting, "bill") if case else "bill"
        bill = f"bill:{adj.claim_id}"
        flow.nodes[bill] = (f"{who} · {what}<br>{format_inr(adj.billed_paise)}", palette.NEUTRAL)
        flow.billed_paise += adj.billed_paise
        for step in adj.steps:
            if step.paid_paise:
                how = "cashless" if step.cashless else "reimbursed"
                flow.flows.append(Flow(bill, step.policy_id, step.paid_paise, how))
                payer_totals[step.policy_id] += step.paid_paise
        if adj.member_oop_paise:
            flow.flows.append(Flow(bill, MEMBER_NODE, adj.member_oop_paise, "family pays"))
            flow.member_paise += adj.member_oop_paise

    for policy_id, total in payer_totals.items():
        insurer = state.coverage.get(policy_id)
        name = f" ({insurer.schedule.insurer_name})" if insurer else ""
        flow.nodes[policy_id] = (
            f"{plan_label(policy_id)}{name} pays<br>{format_inr(total)}",
            colours[policy_id],
        )
    if flow.member_paise:
        flow.nodes[MEMBER_NODE] = (
            f"Family pays<br>{format_inr(flow.member_paise)}",
            palette.MEMBER,
        )
    return flow


def _target_name(key: str) -> str:
    return "the family" if key == MEMBER_NODE else plan_label(key)


def _layout(fig: go.Figure, title: str, subtitle: str, height: int) -> go.Figure:
    fig.update_layout(
        title={
            "text": f"{title}<br><span style='font-size:13px;color:{palette.TEXT_SECONDARY}'>"
            f"{subtitle}</span>",
            "x": 0.02,
            "xanchor": "left",
        },
        font={"family": palette.FONT, "size": 13, "color": palette.TEXT},
        paper_bgcolor=palette.SURFACE,
        plot_bgcolor=palette.SURFACE,
        margin={"l": 24, "r": 24, "t": 84, "b": 24},
        height=height,
        width=960,
    )
    return fig


def sankey_figure(state: AgentState, strategy_id: str | None = None) -> go.Figure:
    flow = cost_flow(state, strategy_id)
    keys = list(flow.nodes)
    index = {key: i for i, key in enumerate(keys)}
    labels = [flow.nodes[k][0] for k in keys]
    link_text = [
        f"{flow.nodes[f.source][0].split('<br>')[0]} → {_target_name(f.target)}: "
        f"{format_inr(f.paise)} ({f.note})"
        for f in flow.flows
    ]
    fig = go.Figure(
        go.Sankey(
            arrangement="snap",
            valueformat="d",
            node={
                "label": labels,
                "color": [flow.nodes[k][1] for k in keys],
                "pad": 28,
                "thickness": 16,
                "line": {"color": palette.SURFACE, "width": 2},
                "hovertemplate": "%{label}<extra></extra>",
            },
            link={
                "source": [index[f.source] for f in flow.flows],
                "target": [index[f.target] for f in flow.flows],
                "value": [f.paise for f in flow.flows],
                "color": [palette.rgba(flow.nodes[f.target][1], 0.35) for f in flow.flows],
                "customdata": link_text,
                "hovertemplate": "%{customdata}<extra></extra>",
            },
            textfont={"family": palette.FONT, "size": 13, "color": palette.TEXT},
        )
    )
    payers = [flow.nodes[k][0].replace("<br>", " ") for k in keys if not k.startswith("bill:")]
    return _layout(
        fig,
        f"Where the family's {format_inr(flow.billed_paise)} of bills goes",
        " · ".join(payers),
        height=440,
    )


def you_pay_rows(state: AgentState, strategy_id: str | None = None) -> list[YouPayRow]:
    strategy = chosen_strategy(state, strategy_id)
    cases = {case.claim_id: case for case in state.cases}
    rows = []
    for adj in strategy.adjudications:
        _check_balances(adj)
        case = cases.get(adj.claim_id)
        who = person_name(state, case.patient_id) if case else adj.claim_id
        what = SETTING_LABEL.get(case.setting, "bill") if case else "bill"
        rows.append(
            YouPayRow(
                label=f"{who} · {what}",
                upfront_paise=adj.upfront_cash_paise,
                final_paise=adj.member_oop_paise,
                cashless_paise=adj.billed_paise - adj.upfront_cash_paise,
            )
        )
    rows.append(
        YouPayRow(
            label="Family total",
            upfront_paise=sum(r.upfront_paise for r in rows),
            final_paise=sum(r.final_paise for r in rows),
            cashless_paise=sum(r.cashless_paise for r in rows),
        )
    )
    return rows


def you_pay_figure(state: AgentState, strategy_id: str | None = None) -> go.Figure:
    rows = you_pay_rows(state, strategy_id)
    labels = [r.label for r in rows]
    total = rows[-1]
    fig = go.Figure()
    for name, values, colour in (
        ("Yours in the end", [r.final_paise for r in rows], palette.MEMBER),
        ("Paid now, comes back later", [r.reimbursed_paise for r in rows], palette.NEUTRAL),
    ):
        fig.add_bar(
            name=name,
            y=labels,
            x=values,
            orientation="h",
            marker={"color": colour, "line": {"color": palette.SURFACE, "width": 2}},
            customdata=[
                f"{r.label}: paid now {format_inr(r.upfront_paise)}, yours in the end "
                f"{format_inr(r.final_paise)}"
                + (f", cashless {format_inr(r.cashless_paise)}" if r.cashless_paise else "")
                for r in rows
            ],
            hovertemplate="%{customdata}<extra></extra>",
        )
    for r in rows:
        fig.add_annotation(
            x=r.upfront_paise,
            y=r.label,
            text=f"  {format_inr(r.upfront_paise)} now → {format_inr(r.final_paise)} after",
            showarrow=False,
            xanchor="left",
            font={"color": palette.TEXT, "size": 13},
        )
    widest = max(r.upfront_paise for r in rows) or 1
    fig.update_layout(
        barmode="stack",
        barcornerradius=4,
        bargap=0.45,
        legend={"orientation": "h", "x": 0, "y": -0.12, "traceorder": "normal"},
        xaxis={
            "range": [0, widest * 1.45],
            "showticklabels": False,
            "showgrid": False,
            "zeroline": True,
            "zerolinecolor": palette.GRID,
        },
        # The row names sit left of the plot; a fixed margin cut them off.
        yaxis={
            "categoryorder": "array",
            "categoryarray": labels[::-1],
            "showgrid": False,
            "automargin": True,
            "ticksuffix": "  ",
        },
    )
    return _layout(
        fig,
        f"You pay {format_inr(total.upfront_paise)} now, "
        f"{format_inr(total.final_paise)} after reimbursement",
        f"Settled cashless with the hospital: {format_inr(total.cashless_paise)} "
        "(never paid by the family)",
        height=120 + 70 * len(rows),
    )
