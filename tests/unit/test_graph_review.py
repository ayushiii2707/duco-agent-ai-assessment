"""Human review: a person stops the case, or corrects what was misread and the run carries on."""

import pytest

from duco import scenarios
from duco.graph.build import approve_all, start_run
from duco.graph.nodes import review
from duco.graph.nodes.routing import MAX_RETRIES
from duco.graph.replay import reading
from duco.graph.trace import read_trace, verify_chain
from duco.schemas import AgentState, TraceEventType

CORRECTED = {
    "action": "continue",
    "reviewer": "Priya Sen",
    "corrections": {"pt_invoice": {"stated_total_paise": 3000000}},
}


@pytest.fixture
def blurred(tmp_path):
    """The blurred-invoice variant, paused at human review after its retries ran out."""
    variant = scenarios.load("blurred_invoice")
    return start_run(runs_dir=tmp_path, png=False, **scenarios.run_kwargs(variant))


def _nodes(run) -> list[str]:
    return [e.node for e in read_trace(run.trace_path) if e.event is TraceEventType.NODE_ENTER]


def test_the_run_pauses_with_the_value_in_doubt_and_its_evidence(blurred):
    [ask] = blurred.pending
    assert ask["kind"] == "human_review" and ask["escalated_from"] == "extract"
    assert [i["check"] for i in ask["issues"]] == ["line_items_sum_to_total"]
    [doc] = ask["documents"]
    total = next(v for v in doc["in_doubt"] if v["field"] == "stated_total_paise")
    # Read as ₹3,000, but the printed text it came from says ₹30,000.
    assert total["value"] == 300000 and total["shown_as"] == "₹3,000"
    assert total["evidence_quote"] == "₹30,000"
    assert [i["amount"] for i in doc["line_items"]] == ["₹2,000", "₹28,000"]
    assert blurred.state.failed_step == "extract"


def test_stop_hands_the_case_over_and_settles_nothing(blurred):
    blurred.resume({"action": "stop", "reviewer": "Priya Sen"})
    assert blurred.pending == []
    state = blurred.state
    assert not state.strategies and not state.submissions and not state.letters
    assert _nodes(blurred)[-2:] == ["human_review", "final_answer"]
    assert "Priya Sen took the case over" in " ".join(
        e.reason or "" for e in read_trace(blurred.trace_path)
    )


def test_a_corrected_total_is_rechecked_and_settles_to_the_main_case(blurred):
    blurred.resume(CORRECTED)
    [gate] = blurred.pending
    assert gate["kind"] == "approval"
    blurred.resume(approve_all(gate))
    assert blurred.pending == []
    state = blurred.state
    total = state.extractions["pt_invoice"].stated_total_paise
    assert total.value == 3000000 and total.confidence == 1.0
    assert state.corrections == {"pt_invoice": {"stated_total_paise": 3000000}}
    # PLAN §4: the family pays ₹6,000 whichever insurer goes first.
    assert {s.total_oop_paise for s in state.strategies} == {600000}
    assert state.retries["extract"] == 0
    nodes = _nodes(blurred)
    # Re-checked, not re-read: still the first read and two retries.
    assert nodes.count("extract") == 3
    after = nodes[nodes.index("human_review") :]
    assert after[:4] == ["human_review", "human_review", "verify_extraction", "clinical_code"]
    events = read_trace(blurred.trace_path)
    confirmed = [e for e in events if "confirmed by Priya Sen" in (e.reason or "")]
    assert confirmed and confirmed[0].detail["was"] == 300000
    assert verify_chain(blurred.trace_path)


def test_an_unreadable_answer_is_asked_again_then_left_with_a_person(blurred):
    blurred.resume("looks fine")
    [again] = blurred.pending
    assert again["kind"] == "human_review" and again["issues"]  # the same issues, asked again
    assert blurred.state.retries["human_review"] == 1
    for _ in range(MAX_RETRIES):
        blurred.resume({"action": "continue", "corrections": {"pt_invoice": {"total": 1}}})
    assert blurred.pending == []
    assert _nodes(blurred)[-1] == "final_answer" and not blurred.state.strategies


@pytest.mark.parametrize(
    "corrections",
    [
        {"no_such_doc": {"stated_total_paise": 1}},
        {"pt_invoice": {"no_such_field": "x"}},
        {"pt_invoice": {"stated_total_paise": "30,000"}},
        {"pt_invoice": {"patient_name": 7}},
    ],
)
def test_corrections_that_cannot_apply_are_rejected(corrections):
    with pytest.raises(ValueError):
        review.apply_corrections({"pt_invoice": reading("pt_invoice")}, corrections, "x")


def test_a_re_read_keeps_what_a_person_confirmed():
    blurred = reading("pt_invoice", {"stated_total_paise": 300000})
    fixed, events = review.keep_confirmed(
        blurred, {"pt_invoice": {"stated_total_paise": 3000000}, "other": {"a": "b"}}
    )
    assert fixed.stated_total_paise.value == 3000000 and events
    assert review.keep_confirmed(blurred, {}) == (blurred, [])


def test_continue_goes_back_to_the_step_that_escalated():
    state = AgentState(run_id="r", failed_step="fetch_coverage")
    state = state.model_copy(
        update={"review": review.ReviewAnswer.model_validate({"action": "continue"})}
    )
    assert review.route_after_review(state)[0] == "fetch_coverage"
    no_step = state.model_copy(update={"failed_step": None})
    assert review.route_after_review(no_step)[0] == "stop"


def test_an_outage_sent_back_by_a_person_is_retried_and_escalates_again(tmp_path):
    run = start_run(runs_dir=tmp_path, png=False, scenario="insurer_outage")
    [ask] = run.pending
    assert ask["escalated_from"] == "fetch_coverage" and ask["documents"] == []
    run.resume({"action": "continue"})
    [again] = run.pending
    assert again["kind"] == "human_review"
    assert _nodes(run).count("fetch_coverage") == 2
