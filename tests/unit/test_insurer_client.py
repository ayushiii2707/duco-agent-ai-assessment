"""The typed insurer client against the in-process mock: results, cross-checks, faults."""

from datetime import date

import pytest
from pydantic import ValidationError

from duco.cob.settlement import run_strategy
from duco.insurers.client import (
    ClaimSubmission,
    DecisionStatus,
    InsurerClient,
    InsurerRateLimited,
    InsurerRejected,
    InsurerResponseInvalid,
    InsurerStaleData,
    InsurerTimeout,
    InsurerUnavailable,
)
from duco.insurers.faults import FaultKind, FaultRule, InsurerScenario, Operation, RandomFaults
from duco.schemas import NetworkStatus, TraceEventType

A_FIRST = ["PLAN-A", "PLAN-B"]
HOSPITAL = "PRV-HOSP-001"


def _outcomes(client: InsurerClient) -> list[tuple[str, str | None]]:
    return [(c.outcome, c.error) for c in client.calls]


def _submit(case, policy_id, prior=None, **kw) -> ClaimSubmission:
    return ClaimSubmission(
        case=case, policy_id=policy_id, payer_sequence=A_FIRST, prior_payer_paid_paise=prior, **kw
    )


# --- Results -----------------------------------------------------------------------------


def test_fetch_coverage_returns_the_shared_coverage_contract(schedules):
    client = InsurerClient.in_process("happy_path")
    coverage = client.fetch_coverage("PLAN-A", ["priya-sen", "aarav-sen"], [HOSPITAL])
    assert coverage.schedule == schedules["PLAN-A"]
    assert coverage.eligible_person_ids == ["priya-sen", "aarav-sen"]
    assert coverage.network_status == {HOSPITAL: NetworkStatus.IN_NETWORK}
    assert coverage.accumulators.sum_insured_used_paise == 0
    assert [c.operation for c in client.calls] == [
        Operation.ELIGIBILITY,
        Operation.ELIGIBILITY,
        Operation.NETWORK,
    ]


def test_eligibility_reports_network_for_a_facility_and_flags_non_members():
    client = InsurerClient.in_process("happy_path")
    b = client.check_eligibility("PLAN-B", "aarav-sen", provider_id=HOSPITAL)
    assert b.eligible and b.member_id == "INS2-118202-01"
    assert b.network_status == NetworkStatus.OUT_OF_NETWORK
    assert b.sum_insured_remaining_paise == 30000000
    stranger = client.check_eligibility("PLAN-B", "x-sen")
    assert not stranger.eligible and stranger.member_id is None


def test_network_status_maps_to_cashless():
    client = InsurerClient.in_process("happy_path")
    assert client.network_status("PLAN-A", HOSPITAL).cashless_available
    b = client.network_status("PLAN-B", HOSPITAL)
    assert b.status == NetworkStatus.OUT_OF_NETWORK and not b.cashless_available


def test_main_case_matches_the_engine_and_the_golden_numbers(cases, schedules):
    """PLAN §4, A first for both claims, end to end through the insurers."""
    pt, surgery = cases
    engine = run_strategy(cases, schedules, {c.claim_id: A_FIRST for c in cases})
    steps = {(a.claim_id, s.policy_id): s for a in engine.adjudications for s in a.steps}
    client = InsurerClient.in_process("main")

    pt_a = client.submit_claim(_submit(pt, "PLAN-A"))
    pt_b = client.submit_claim(_submit(pt, "PLAN-B", prior=pt_a.adjudication.paid_paise))
    assert (pt_a.adjudication.paid_paise, pt_b.adjudication.paid_paise) == (900000, 1500000)
    assert pt_a.filing_deadline == date(2026, 12, 20)

    # Rollover is visible at the insurer: Plan A's family deductible has ₹5,000 left.
    after = client.check_eligibility("PLAN-A", "aarav-sen")
    assert after.accumulators.family_deductible_met_paise == 1000000
    assert after.sum_insured_remaining_paise == 49100000

    surg_a = client.submit_preauth(_submit(surgery, "PLAN-A", attachments=["surgeon_estimate"]))
    assert surg_a.status == DecisionStatus.APPROVED and surg_a.cashless
    assert surg_a.adjudication.paid_paise == 40050000
    assert surg_a.reference == "INSURER-1-PA-00001"

    surg_b = client.submit_preauth(_submit(surgery, "PLAN-B", prior=40050000))
    assert surg_b.status == DecisionStatus.QUERIED
    assert surg_b.query.requested_documents == ["mri_report"]
    assert surg_b.adjudication is None

    surg_b = client.answer_query(surg_b, attachments=["mri_report"], message="MRI attached")
    assert surg_b.status == DecisionStatus.APPROVED and not surg_b.cashless
    assert surg_b.adjudication.paid_paise == 4950000
    assert surg_b.adjudication.independent_payable_paise == 18800000

    for decision in (pt_a, pt_b, surg_a, surg_b):
        assert decision.discrepancies(steps[decision.claim_id, decision.policy_id]) == []


def test_discrepancies_name_the_field_that_differs(cases, schedules):
    engine = run_strategy(cases, schedules, {c.claim_id: A_FIRST for c in cases})
    surgery_step = engine.adjudications[1].steps[0]
    # Without the PT claim first, the insurer applies the full ₹10,000 deductible.
    decision = InsurerClient.in_process("happy_path").submit_preauth(_submit(cases[1], "PLAN-A"))
    diffs = decision.discrepancies(surgery_step)
    assert any(d.startswith("deductible_applied_paise") for d in diffs)
    assert any(d.startswith("paid_paise") for d in diffs)


def test_denied_preauth_is_a_decision_not_an_error(cases):
    decision = InsurerClient.in_process("happy_path").submit_preauth(_submit(cases[0], "PLAN-A"))
    assert decision.status == DecisionStatus.DENIED
    assert decision.errors == ["no-preauth-for-opd"]


def test_submission_validates_the_payer_order(cases):
    with pytest.raises(ValidationError, match="prior_payer_paid_paise"):
        _submit(cases[1], "PLAN-B")
    with pytest.raises(ValidationError, match="not in payer_sequence"):
        ClaimSubmission(case=cases[1], policy_id="PLAN-C", payer_sequence=A_FIRST)


def test_answer_query_needs_an_open_query(cases):
    client = InsurerClient.in_process("happy_path")
    approved = client.submit_preauth(_submit(cases[1], "PLAN-A"))
    with pytest.raises(ValueError, match="no open query"):
        client.answer_query(approved, attachments=["mri_report"])


# --- Faults, retries and typed errors ----------------------------------------------------


def test_503_is_retried_and_recovers_with_a_traceable_record():
    seen = []
    client = InsurerClient.in_process("insurer_503", on_call=seen.append)
    result = client.check_eligibility("PLAN-A", "priya-sen")
    assert result.eligible
    assert _outcomes(client) == [("retry", "unavailable"), ("ok", None)]
    assert seen == client.calls
    retry, ok = client.calls
    assert retry.trace_event == TraceEventType.RETRY and retry.status_code == 503
    assert "retrying in 0.5s" in retry.trace_reason
    assert ok.trace_event == TraceEventType.TOOL_CALL
    assert retry.trace_detail()["error"] == "unavailable"


def test_outage_exhausts_retries_and_routes_to_human_review():
    client = InsurerClient.in_process("insurer_outage")
    with pytest.raises(InsurerUnavailable) as caught:
        client.check_eligibility("PLAN-A", "priya-sen")
    err = caught.value
    assert err.attempts == 3 and err.exhausted
    assert _outcomes(client) == [
        ("retry", "unavailable"),
        ("retry", "unavailable"),
        ("failed", "unavailable"),
    ]
    assert client.calls[-1].trace_event == TraceEventType.ERROR
    issue = err.to_issue("fetch_coverage")
    assert issue.check == "insurer_unavailable" and not issue.retryable
    assert "human review" in issue.hint
    # The other insurer is unaffected.
    assert client.check_eligibility("PLAN-B", "aarav-sen").eligible


def test_rate_limit_waits_for_retry_after():
    waits = []
    client = InsurerClient.in_process("rate_limited", sleep=waits.append)
    client.check_eligibility("PLAN-A", "priya-sen")
    assert waits == [2.0]
    assert _outcomes(client) == [("retry", "rate_limited"), ("ok", None)]


def test_backoff_doubles_up_to_the_cap():
    waits = []
    client = InsurerClient.in_process("insurer_outage", sleep=waits.append)
    with pytest.raises(InsurerUnavailable):
        client.check_eligibility("PLAN-A", "priya-sen")
    assert waits == [0.5, 1.0]


def test_timeout_then_idempotent_resubmission(cases):
    client = InsurerClient.in_process("timeout")
    decision = client.submit_preauth(_submit(cases[1], "PLAN-A"))
    assert decision.status == DecisionStatus.APPROVED
    assert _outcomes(client) == [("retry", "timeout"), ("ok", None)]


def test_stale_accumulators_are_requeried():
    client = InsurerClient.in_process("stale_accumulators")
    result = client.check_eligibility("PLAN-A", "priya-sen")
    assert result.eligible
    assert _outcomes(client) == [("retry", "stale_data"), ("ok", None)]


def test_missing_field_is_an_invalid_response_then_recovers():
    client = InsurerClient.in_process("missing_field")
    client.check_eligibility("PLAN-B", "aarav-sen")
    assert _outcomes(client) == [("retry", "response_invalid"), ("ok", None)]


@pytest.mark.parametrize(
    ("kind", "operation", "error"),
    [
        (FaultKind.TIMEOUT, Operation.NETWORK, InsurerTimeout),
        (FaultKind.RATE_LIMITED, Operation.NETWORK, InsurerRateLimited),
        (FaultKind.MISSING_FIELD, Operation.NETWORK, InsurerResponseInvalid),
        (FaultKind.STALE_ACCUMULATORS, Operation.ELIGIBILITY, InsurerStaleData),
    ],
)
def test_each_fault_raises_its_typed_error_when_it_persists(kind, operation, error):
    scenario = InsurerScenario(name="t", rules=[FaultRule(operation=operation, kind=kind)])
    client = InsurerClient.in_process(scenario)
    with pytest.raises(error) as caught:
        if operation == Operation.NETWORK:
            client.network_status("PLAN-A", HOSPITAL)
        else:
            client.check_eligibility("PLAN-A", "priya-sen")
    assert caught.value.exhausted and caught.value.attempts == 3


def test_rejection_is_not_retried():
    client = InsurerClient.in_process("happy_path")
    with pytest.raises(InsurerRejected) as caught:
        client.check_eligibility("PLAN-Z", "priya-sen")
    assert caught.value.status_code == 404 and caught.value.attempts == 1
    assert not caught.value.exhausted and not caught.value.to_issue("n").retryable
    assert _outcomes(client) == [("failed", "rejected")]


def test_seeded_random_faults_replay_identically():
    scenario = InsurerScenario(name="chaos", random_faults=RandomFaults(seed=11, rate=0.5))

    def run() -> list[tuple[str, str | None]]:
        client = InsurerClient.in_process(scenario)
        for policy, person in [("PLAN-A", "priya-sen"), ("PLAN-B", "aarav-sen")] * 3:
            try:
                client.check_eligibility(policy, person)
                client.network_status(policy, HOSPITAL)
            except (InsurerTimeout, InsurerUnavailable, InsurerRateLimited):
                pass
        return _outcomes(client)

    first = run()
    assert first == run()
    assert any(outcome == "retry" for outcome, _ in first)
