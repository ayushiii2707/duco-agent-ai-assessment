"""Cost-flow Sankey, 'you pay' bar and breakdown page, drawn from the fixture strategies."""

import pytest

from duco.graph.nodes import stubs
from duco.outputs import palette
from duco.outputs.sankey import (
    MEMBER_NODE,
    chosen_strategy,
    cost_flow,
    sankey_figure,
    you_pay_figure,
    you_pay_rows,
)
from duco.schemas import AgentState, Person
from tests.conftest import load_fixture

RECOMMENDED = "pt-A-first__surgery-A-first"
SURGERY_B_FIRST = "pt-A-first__surgery-B-first"


@pytest.fixture
def state(cases, strategies, recommendation) -> AgentState:
    people = [Person.model_validate(p) for p in load_fixture("extracted_cases.json")["people"]]
    base = AgentState(run_id="t", people=people, cases=cases)
    coverage = stubs.fetch_coverage(base)["coverage"]
    return base.model_copy(
        update={
            "coverage": coverage,
            "strategies": [s.model_copy(deep=True) for s in strategies],
            "recommendation": recommendation,
        }
    )


def _totals(flow):
    totals: dict[str, int] = {}
    for f in flow.flows:
        totals[f.target] = totals.get(f.target, 0) + f.paise
    return totals


def test_cost_flow_matches_the_golden_split(state):
    flow = cost_flow(state)
    assert flow.strategy_id == RECOMMENDED
    # PLAN §4: A pays 9,000 + 4,00,500; B pays 15,000 + 49,500; the family pays 6,000.
    assert _totals(flow) == {"PLAN-A": 40_950_000, "PLAN-B": 6_450_000, MEMBER_NODE: 600_000}
    assert sum(f.paise for f in flow.flows) == flow.billed_paise == 48_000_000
    assert "₹4,09,500" in flow.nodes["PLAN-A"][0] and "Insurer1" in flow.nodes["PLAN-A"][0]
    assert "₹6,000" in flow.nodes[MEMBER_NODE][0]
    assert flow.nodes["bill:CLM-SURG-AARAV"][0] == "Aarav Sen · hospital bill<br>₹4,50,000"
    cashless = [f for f in flow.flows if f.note == "cashless"]
    assert [(f.target, f.paise) for f in cashless] == [("PLAN-A", 40_050_000)]


def test_a_payer_keeps_its_colour_whatever_order_it_pays_in(state):
    first = cost_flow(state, RECOMMENDED).nodes
    other = cost_flow(state, SURGERY_B_FIRST).nodes
    assert first["PLAN-A"][1] == other["PLAN-A"][1] == palette.PAYER_SLOTS[0]
    assert first["PLAN-B"][1] == other["PLAN-B"][1] == palette.PAYER_SLOTS[1]
    assert first[MEMBER_NODE][1] == palette.MEMBER


def test_an_unbalanced_adjudication_is_refused_not_drawn(state):
    adj = chosen_strategy(state).adjudications[0]
    adj.member_oop_paise += 100
    with pytest.raises(ValueError, match="!= billed"):
        cost_flow(state)
    with pytest.raises(ValueError, match="!= billed"):
        you_pay_rows(state)


def test_strategy_choice(state):
    assert chosen_strategy(state, SURGERY_B_FIRST).strategy_id == SURGERY_B_FIRST
    with pytest.raises(ValueError, match="unknown strategy"):
        chosen_strategy(state, "nope")
    ranked = state.model_copy(update={"recommendation": None})
    assert chosen_strategy(ranked).rank == 1
    with pytest.raises(ValueError, match="no strategies"):
        chosen_strategy(state.model_copy(update={"strategies": []}))


def test_you_pay_now_and_after_reimbursement(state):
    pt, surgery, family = you_pay_rows(state)
    assert (pt.upfront_paise, pt.final_paise, pt.cashless_paise) == (3_000_000, 600_000, 0)
    assert (surgery.upfront_paise, surgery.final_paise) == (4_950_000, 0)
    assert surgery.cashless_paise == 40_050_000
    assert family.label == "Family total"
    assert (family.upfront_paise, family.final_paise) == (7_950_000, 600_000)
    assert family.reimbursed_paise == 7_350_000
    # Without cashless, the whole surgery bill is paid upfront.
    _, surgery_b, _ = you_pay_rows(state, SURGERY_B_FIRST)
    assert surgery_b.upfront_paise == 45_000_000 and surgery_b.cashless_paise == 0


def test_figures_carry_amounts_in_text(state):
    sankey = sankey_figure(state)
    trace = sankey.data[0]
    assert sum(trace.link.value) == 48_000_000
    assert any("₹4,09,500" in label for label in trace.node.label)
    assert "₹4,80,000" in sankey.layout.title.text
    bar = you_pay_figure(state)
    assert "You pay ₹79,500 now, ₹6,000 after reimbursement" in bar.layout.title.text
    notes = [a.text for a in bar.layout.annotations]
    assert any("₹49,500 now → ₹0 after" in n for n in notes)
    assert {t.name for t in bar.data} == {"Yours in the end", "Paid now, comes back later"}
