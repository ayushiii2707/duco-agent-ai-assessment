"""The mock insurer endpoints, called directly through FastAPI's in-process TestClient."""

from datetime import UTC, date, datetime

import httpx
import pytest
from fastapi.testclient import TestClient

from duco.insurers import fhir
from duco.insurers import mapping as m
from duco.insurers.api import create_app
from duco.insurers.faults import FaultKind, FaultRule, InsurerScenario, Operation

NOW = datetime(2026, 12, 4, 10, 0, tzinfo=UTC)


def _client(scenario="happy_path") -> TestClient:
    return TestClient(create_app(scenario, clock=lambda: NOW))


def _eligibility(person="priya-sen", facility=None, when=date(2026, 12, 15)) -> dict:
    return fhir.CoverageEligibilityRequest(
        purpose=["validation", "benefits"],
        patient=m.patient_ref(person),
        serviced_date=when,
        created=NOW,
        insurer=fhir.Reference(reference="Organization/PLAN-A"),
        facility=fhir.Reference(reference=f"Organization/{facility}") if facility else None,
    ).to_json()


def _claim(case, policy_id, use, sequence=("PLAN-A", "PLAN-B"), **kw) -> dict:
    return m.claim_from_case(
        case, policy_id=policy_id, payer_sequence=list(sequence), use=use, created=NOW, **kw
    ).to_json()


def _benefits(body: dict) -> dict[str, dict]:
    return {
        b["type"]["coding"][0]["code"]: b
        for item in body["insurance"][0]["item"]
        for b in item.get("benefit", [])
    }


def test_unknown_policy_is_a_404_operation_outcome():
    r = _client().post("/fhir/PLAN-Z/CoverageEligibilityRequest", json=_eligibility())
    assert r.status_code == 404
    assert r.json()["resourceType"] == "OperationOutcome"


def test_malformed_body_is_a_422_operation_outcome():
    r = _client().post("/fhir/PLAN-A/Claim", json={"resourceType": "Claim"})
    assert r.status_code == 422
    assert r.json()["issue"][0]["code"] == "invalid"


def test_eligibility_returns_benefits_and_accumulators_as_fhir():
    r = _client().post(
        "/fhir/PLAN-A/CoverageEligibilityRequest", json=_eligibility(facility="PRV-HOSP-001")
    )
    body = r.json()
    assert r.status_code == 200 and r.headers["content-type"] == "application/fhir+json"
    assert body["resourceType"] == "CoverageEligibilityResponse"
    assert body["insurance"][0]["inforce"] is True
    benefits = _benefits(body)
    assert benefits["sum-insured"]["allowedMoney"] == {"value": "500000.00", "currency": "INR"}
    assert benefits["deductible-family"]["allowedMoney"]["value"] == "15000.00"
    assert benefits["opd_physiotherapy:priya-sen"]["usedMoney"]["value"] == "0.00"
    inpatient = next(
        i for i in body["insurance"][0]["item"] if i["category"]["coding"][0]["code"] == "inpatient"
    )
    assert inpatient["network"] is True and inpatient["authorizationRequired"] is True


def test_eligibility_for_a_non_member_or_outside_the_policy_year_is_not_inforce():
    client = _client()
    stranger = client.post("/fhir/PLAN-A/CoverageEligibilityRequest", json=_eligibility("x-sen"))
    late = client.post(
        "/fhir/PLAN-A/CoverageEligibilityRequest", json=_eligibility(when=date(2027, 4, 2))
    )
    for r in (stranger, late):
        assert r.json()["insurance"][0]["inforce"] is False
        assert r.json()["insurance"][0]["item"] == [] or "item" not in r.json()["insurance"][0]


@pytest.mark.parametrize(
    ("policy", "status", "cashless"),
    [("PLAN-A", "in_network", True), ("PLAN-B", "out_of_network", False)],
)
def test_network_status_decides_cashless(policy, status, cashless):
    r = _client().get(f"/fhir/{policy}/Organization/PRV-HOSP-001/$network-status")
    params = fhir.Parameters.model_validate(r.json())
    assert params.get("network-status").value_code == status
    assert params.get("cashless-available").value_boolean is cashless


def test_settled_claim_credits_accumulators_once_even_if_resubmitted(cases):
    client = _client()
    pt = cases[0]
    first = client.post("/fhir/PLAN-A/Claim", json=_claim(pt, "PLAN-A", "claim")).json()
    again = client.post("/fhir/PLAN-A/Claim", json=_claim(pt, "PLAN-A", "claim")).json()
    assert first == again
    assert first["outcome"] == "complete"
    benefit = next(t for t in first["total"] if t["category"]["coding"][0]["code"] == "benefit")
    assert benefit["amount"]["value"] == "9000.00"

    body = client.post("/fhir/PLAN-A/CoverageEligibilityRequest", json=_eligibility()).json()
    benefits = _benefits(body)
    assert benefits["sum-insured"]["usedMoney"]["value"] == "9000.00"
    assert benefits["deductible-family"]["usedMoney"]["value"] == "10000.00"


def test_preauth_is_only_for_inpatient_admissions(cases):
    body = _client().post("/fhir/PLAN-A/Claim", json=_claim(cases[0], "PLAN-A", "preauthorization"))
    assert body.json()["outcome"] == "error"
    assert "reimbursement-only" in body.json()["disposition"]


def test_second_insurer_needs_the_prior_payment(cases):
    body = (
        _client()
        .post("/fhir/PLAN-B/Claim", json=_claim(cases[1], "PLAN-B", "preauthorization"))
        .json()
    )
    assert body["outcome"] == "error"
    assert body["error"][0]["code"]["coding"][0]["code"] == "prior-payer-missing"


def test_claim_for_a_non_member_is_an_error_outcome(cases):
    stranger = cases[1].model_copy(update={"patient_id": "x-sen"})
    body = _client().post("/fhir/PLAN-A/Claim", json=_claim(stranger, "PLAN-A", "preauthorization"))
    assert body.json()["outcome"] == "error"


def test_query_pends_until_the_requested_document_arrives(cases):
    client = _client("main")
    claim = _claim(cases[1], "PLAN-B", "preauthorization", prior_payer_paid_paise=40050000)
    pended = client.post("/fhir/PLAN-B/Claim", json=claim).json()
    assert pended["outcome"] == "queued"
    comm = pended["contained"][0]
    assert comm["resourceType"] == "Communication"
    assert comm["reasonCode"][0]["coding"][0]["code"] == "mri_report"
    assert pended["communicationRequest"] == [{"reference": f"#{comm['id']}"}]

    def reply(*docs):
        return fhir.Communication(
            in_response_to=[fhir.Reference(reference=f"Communication/{comm['id']}")],
            sent=NOW,
            sender=fhir.Reference(display="hospital"),
            payload=[
                fhir.CommunicationPayload(content_attachment=fhir.Attachment(title=d)) for d in docs
            ],
        ).to_json()

    still = client.post("/fhir/PLAN-B/Communication", json=reply("surgeon_estimate")).json()
    assert still["outcome"] == "queued" and "mri_report" in still["disposition"]

    done = client.post("/fhir/PLAN-B/Communication", json=reply("mri_report")).json()
    assert done["outcome"] == "complete" and done["preAuthRef"].startswith("INSURER-2-PA-")

    # Resubmitting the claim now returns the settled response, not a fresh query.
    assert client.post("/fhir/PLAN-B/Claim", json=claim).json() == done


def test_reply_to_an_unknown_query_is_404():
    reply = fhir.Communication(
        in_response_to=[fhir.Reference(reference="Communication/nope")],
        sent=NOW,
        sender=fhir.Reference(display="hospital"),
    )
    r = _client("main").post("/fhir/PLAN-B/Communication", json=reply.to_json())
    assert r.status_code == 404


# --- Fault injection at the HTTP level -------------------------------------------------


def _scenario(kind, operation=Operation.ELIGIBILITY, **kw) -> InsurerScenario:
    return InsurerScenario(
        name="t", rules=[FaultRule(operation=operation, kind=kind, calls=[1], **kw)]
    )


def test_server_error_fault_then_recovery():
    client = _client(_scenario(FaultKind.SERVER_ERROR, status_code=502))
    first = client.post("/fhir/PLAN-A/CoverageEligibilityRequest", json=_eligibility())
    second = client.post("/fhir/PLAN-A/CoverageEligibilityRequest", json=_eligibility())
    assert first.status_code == 502 and first.json()["issue"][0]["code"] == "transient"
    assert second.status_code == 200


def test_rate_limit_fault_sends_retry_after():
    client = _client(_scenario(FaultKind.RATE_LIMITED, retry_after_s=3))
    r = client.post("/fhir/PLAN-A/CoverageEligibilityRequest", json=_eligibility())
    assert r.status_code == 429 and r.headers["Retry-After"] == "3"


def test_timeout_fault_raises_in_process():
    client = _client(_scenario(FaultKind.TIMEOUT, operation=Operation.NETWORK))
    with pytest.raises(httpx.ReadTimeout):
        client.get("/fhir/PLAN-A/Organization/PRV-HOSP-001/$network-status")
    assert client.get("/fhir/PLAN-A/Organization/PRV-HOSP-001/$network-status").status_code == 200


def test_stale_fault_serves_an_old_snapshot(cases):
    stale_second = FaultRule(
        operation=Operation.ELIGIBILITY, kind=FaultKind.STALE_ACCUMULATORS, calls=[2]
    )
    client = _client(InsurerScenario(name="t", rules=[stale_second]))
    client.post("/fhir/PLAN-A/Claim", json=_claim(cases[0], "PLAN-A", "claim"))
    fresh = client.post("/fhir/PLAN-A/CoverageEligibilityRequest", json=_eligibility()).json()
    stale = client.post("/fhir/PLAN-A/CoverageEligibilityRequest", json=_eligibility()).json()
    assert _benefits(fresh)["sum-insured"]["usedMoney"]["value"] == "9000.00"
    assert _benefits(stale)["sum-insured"]["usedMoney"]["value"] == "0.00"
    assert stale["meta"]["lastUpdated"] < fresh["meta"]["lastUpdated"]


def test_missing_field_fault_drops_a_required_element():
    client = _client(_scenario(FaultKind.MISSING_FIELD))
    body = client.post("/fhir/PLAN-A/CoverageEligibilityRequest", json=_eligibility()).json()
    assert "insurance" not in body


def test_fault_counters_are_per_policy_and_operation():
    client = _client(_scenario(FaultKind.SERVER_ERROR))
    assert client.post("/fhir/PLAN-A/CoverageEligibilityRequest", json=_eligibility()).is_error
    assert client.post("/fhir/PLAN-B/CoverageEligibilityRequest", json=_eligibility()).is_error
    assert client.get("/fhir/PLAN-A/Organization/X/$network-status").is_success
