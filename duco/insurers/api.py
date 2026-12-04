"""FastAPI mock insurer: NHCX/FHIR-shaped endpoints for PLAN-A and PLAN-B, with faults.

Endpoints, each under `/fhir/{policy_id}`:
- `POST /CoverageEligibilityRequest` → CoverageEligibilityResponse: membership, benefits
  and accumulators (sum insured, deductible, OPD limits), and network status when a
  facility is given.
- `GET /Organization/{provider_id}/$network-status` → Parameters: in or out of network,
  which decides cashless vs reimbursement.
- `POST /Claim` (`use` = preauthorization | claim) → ClaimResponse with the insurer's own
  adjudication, computed by `duco.cob` from the same plan JSONs, for cross-checking.
  A query is a pended (`queued`) ClaimResponse with the insurer's Communication contained.
- `POST /Communication` → ClaimResponse: the provider's reply to a query, with attachments.

The insurer is stateful: settled claims (`use=claim`) credit its accumulators, and a
resubmitted Claim (same identifier) returns the stored response without settling twice.
Failure injection follows an `InsurerScenario` (see `duco.insurers.faults`).
"""

import asyncio
import sys
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Literal

import httpx
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from duco.cob.money import format_inr
from duco.cob.settlement import settle_policy
from duco.insurers import fhir, load_plan_schedules
from duco.insurers import mapping as m
from duco.insurers.faults import FaultKind, FaultRule, InsurerScenario, Operation, load_scenario
from duco.schemas import (
    Accumulators,
    CareSetting,
    LimitBasis,
    NetworkStatus,
    PolicySchedule,
    Position,
    SettlementStep,
)

STALE_AGE = timedelta(days=7)
"""How old a stale snapshot claims to be."""
FHIR_JSON = "application/fhir+json"

TimeoutMode = Literal["raise", "sleep"]
Clock = Callable[[], datetime]


def _now() -> datetime:
    return datetime.now(UTC)


@dataclass
class StoredClaim:
    claim: fhir.Claim
    response: fhir.ClaimResponse
    query: fhir.Communication | None = None
    requested: tuple[str, ...] = ()


class InsurerBackend:
    """Everything the mock insurers remember between calls."""

    def __init__(
        self,
        scenario: InsurerScenario,
        schedules: dict[str, PolicySchedule],
        accumulators: dict[str, Accumulators],
        timeout_mode: TimeoutMode,
        clock: Clock,
    ) -> None:
        self.scenario = scenario
        self.schedules = schedules
        self.snapshot = {
            pid: accumulators.get(pid, Accumulators(policy_id=pid)) for pid in schedules
        }
        self.accumulators = dict(self.snapshot)
        self.timeout_mode = timeout_mode
        self.clock = clock
        self.calls: Counter[tuple[str, Operation]] = Counter()
        self.claims: dict[tuple[str, str, str], StoredClaim] = {}
        """Keyed by (policy_id, use, claim identifier)."""
        self.queries: dict[str, tuple[str, str, str]] = {}
        """Communication id → claim key."""
        self._ids: Counter[str] = Counter()

    def next_fault(self, policy_id: str, operation: Operation) -> FaultRule | None:
        self.calls[policy_id, operation] += 1
        return self.scenario.fault_for(policy_id, operation, self.calls[policy_id, operation])

    def new_id(self, prefix: str) -> str:
        self._ids[prefix] += 1
        return f"{prefix}-{self._ids[prefix]:05d}"


# --- Helpers -----------------------------------------------------------------------------


def _fhir(resource: fhir.FhirModel | dict, status_code: int = 200) -> JSONResponse:
    body = resource if isinstance(resource, dict) else resource.to_json()
    return JSONResponse(body, status_code=status_code, media_type=FHIR_JSON)


def _outcome(status_code: int, code: str, diagnostics: str) -> JSONResponse:
    issue = fhir.OperationOutcomeIssue(severity="error", code=code, diagnostics=diagnostics)
    return _fhir(fhir.OperationOutcome(issue=[issue]), status_code)


def _insurer_ref(schedule: PolicySchedule) -> fhir.Reference:
    return fhir.Reference(
        reference=f"Organization/{schedule.insurer_id}", display=schedule.insurer_name
    )


def network_status(schedule: PolicySchedule, provider_id: str) -> NetworkStatus:
    if provider_id in schedule.network_provider_ids:
        return NetworkStatus.IN_NETWORK
    return NetworkStatus.OUT_OF_NETWORK


def _benefit(code: str, allowed: int, used: int | None = None) -> fhir.Benefit:
    return fhir.Benefit(
        type=fhir.CodeableConcept.of(fhir.BENEFIT_TYPE, code),
        allowed_money=m.money(allowed),
        used_money=None if used is None else m.money(used),
    )


def _category(code: str) -> fhir.CodeableConcept:
    return fhir.CodeableConcept.of(fhir.BENEFIT_CATEGORY, code)


# --- Eligibility -------------------------------------------------------------------------


def eligibility_response(
    backend: InsurerBackend,
    schedule: PolicySchedule,
    request: fhir.CoverageEligibilityRequest,
    *,
    stale: bool,
    lapsed: bool = False,
) -> fhir.CoverageEligibilityResponse:
    person = m.ref_id(request.patient, "Patient")
    now = backend.clock()
    when = request.serviced_date or now.date()
    member = schedule.membership_for(person)
    in_year = schedule.policy_year_start <= when <= schedule.policy_year_end
    inforce = member is not None and in_year and not lapsed
    acc = (backend.snapshot if stale else backend.accumulators)[schedule.policy_id]

    items: list[fhir.EligibilityItem] = []
    if inforce:
        items.append(
            fhir.EligibilityItem(
                category=_category("sum-insured"),
                description="Family floater sum insured" if schedule.floater else "Sum insured",
                benefit=[
                    _benefit("sum-insured", schedule.sum_insured_paise, acc.sum_insured_used_paise)
                ],
            )
        )
        if schedule.deductible is not None:
            deductible = [
                _benefit(
                    "deductible-person",
                    schedule.deductible.per_person_paise,
                    acc.deductible_met_paise.get(person, 0),
                )
            ]
            if schedule.deductible.family_max_paise is not None:
                deductible.append(
                    _benefit(
                        "deductible-family",
                        schedule.deductible.family_max_paise,
                        acc.family_deductible_met_paise,
                    )
                )
            items.append(
                fhir.EligibilityItem(
                    category=_category("deductible"),
                    description="Policy-year deductible (assumed policy term)",
                    benefit=deductible,
                )
            )
        limits = [(b, "opd") for b in schedule.opd_benefits]
        limits += [(s, "sub-limit") for s in schedule.sub_limits]
        for limit, category in limits:
            key = _usage_key(limit.key, limit.basis, person)
            used = acc.benefit_used_paise.get(key, 0) if key else None
            items.append(
                fhir.EligibilityItem(
                    category=_category(category),
                    product_or_service=fhir.CodeableConcept(
                        coding=[fhir.Coding(system=fhir.CPT, code=c) for c in limit.cpt_codes]
                    ),
                    description=limit.description,
                    benefit=[_benefit(key or limit.key, limit.limit_paise, used)],
                    authorization_required=False if category == "opd" else None,
                )
            )
        facility = m.ref_id(request.facility, "Organization") if request.facility else None
        items.append(
            fhir.EligibilityItem(
                category=_category("inpatient"),
                description=(
                    "Planned inpatient admission: cashless needs pre-authorization at a "
                    "network hospital; otherwise reimbursement"
                ),
                network=(
                    network_status(schedule, facility) == NetworkStatus.IN_NETWORK
                    if facility
                    else None
                ),
                authorization_required=True,
            )
        )

    if member is None:
        disposition = f"{person} is not covered under {schedule.policy_number}"
    elif not in_year:
        disposition = f"{when} is outside the policy year"
    else:
        disposition = "Policy in force (all terms are assumed, synthetic policy terms)"
    return fhir.CoverageEligibilityResponse(
        id=backend.new_id(f"{schedule.policy_id}-CER"),
        meta=fhir.Meta(last_updated=now - STALE_AGE if stale else now),
        purpose=request.purpose,
        patient=request.patient,
        created=now,
        request=fhir.Reference(reference=f"CoverageEligibilityRequest/{request.id or 'inline'}"),
        outcome="complete",
        disposition=disposition,
        insurer=_insurer_ref(schedule),
        insurance=[
            fhir.EligibilityResponseInsurance(
                coverage=m.coverage_ref(schedule.policy_id),
                inforce=inforce,
                benefit_period=fhir.Period(
                    start=schedule.policy_year_start, end=schedule.policy_year_end
                ),
                item=items,
            )
        ],
    )


def _usage_key(key: str, basis: LimitBasis, person: str) -> str | None:
    if basis == LimitBasis.PER_PERSON_YEAR:
        return Accumulators.usage_key(key, person)
    if basis == LimitBasis.PER_FAMILY_YEAR:
        return Accumulators.usage_key(key, None)
    return None


# --- Claims ------------------------------------------------------------------------------


def _response(
    backend: InsurerBackend,
    schedule: PolicySchedule,
    claim: fhir.Claim,
    outcome: fhir.Outcome,
    disposition: str,
    **extra,
) -> fhir.ClaimResponse:
    extra.setdefault("total", [_total(fhir.ADJUDICATION, "submitted", m.to_paise(claim.total))])
    return fhir.ClaimResponse(
        id=backend.new_id(f"{schedule.policy_id}-CR"),
        identifier=claim.identifier,
        type=claim.type,
        use=claim.use,
        patient=claim.patient,
        created=backend.clock(),
        insurer=_insurer_ref(schedule),
        request=fhir.Reference(reference=f"Claim/{claim.identifier[0].value}"),
        outcome=outcome,
        disposition=disposition,
        **extra,
    )


def _total(system: str, code: str, paise: int) -> fhir.ClaimResponseTotal:
    return fhir.ClaimResponseTotal(
        category=fhir.CodeableConcept.of(system, code), amount=m.money(paise)
    )


def _error(
    backend: InsurerBackend, schedule: PolicySchedule, claim: fhir.Claim, code: str, text: str
) -> fhir.ClaimResponse:
    return _response(
        backend,
        schedule,
        claim,
        "error",
        text,
        error=[fhir.ClaimResponseError(code=fhir.CodeableConcept.of(fhir.CLAIM_ERROR, code))],
    )


def adjudicate(
    backend: InsurerBackend, schedule: PolicySchedule, claim: fhir.Claim
) -> fhir.ClaimResponse:
    """Settle (`use=claim`) or authorize (`use=preauthorization`) under this policy alone."""
    pid = schedule.policy_id
    if claim.use == "predetermination":
        return _error(
            backend, schedule, claim, "unsupported-use", "Predetermination is not offered"
        )
    try:
        case = m.case_from_claim(claim)
    except ValueError as exc:
        return _error(backend, schedule, claim, "invalid-claim", f"Claim could not be read: {exc}")

    focal = [i for i in claim.insurance if i.focal]
    if len(focal) != 1 or focal[0].coverage.id != pid:
        return _error(
            backend, schedule, claim, "not-focal", f"{pid} must be the one focal coverage"
        )
    if focal[0].sequence not in (1, 2):
        return _error(
            backend, schedule, claim, "sequence", "Only first or second payer is modelled"
        )
    if schedule.membership_for(case.patient_id) is None:
        return _error(
            backend,
            schedule,
            claim,
            "not-covered",
            f"{case.patient_id} is not covered under {schedule.policy_number}",
        )
    if claim.use == "preauthorization" and case.setting != CareSetting.INPATIENT:
        return _error(
            backend,
            schedule,
            claim,
            "no-preauth-for-opd",
            "Pre-authorization applies to planned inpatient admissions; OPD claims are "
            "reimbursement-only and need none",
        )

    position = Position.FIRST if focal[0].sequence == 1 else Position.SECOND
    prior = m.prior_payer_paid_paise(claim)
    if position == Position.SECOND and prior is None:
        return _error(
            backend,
            schedule,
            claim,
            "prior-payer-missing",
            "As second insurer we need the amount the first insurer paid or approved",
        )
    balance = case.total_paise - (prior or 0)
    if balance < 0:
        return _error(backend, schedule, claim, "prior-payer-excess", "Prior payment exceeds bill")

    case = case.model_copy(
        update={
            "provider": case.provider.model_copy(
                update={
                    "network_status": {pid: network_status(schedule, case.provider.provider_id)}
                }
            )
        }
    )
    step, updated = settle_policy(case, schedule, backend.accumulators[pid], position, balance)
    if claim.use == "claim":
        backend.accumulators[pid] = updated
    return _settled(backend, schedule, claim, step)


def _settled(
    backend: InsurerBackend, schedule: PolicySchedule, claim: fhir.Claim, step: SettlementStep
) -> fhir.ClaimResponse:
    adj, duco = fhir.ADJUDICATION, fhir.DUCO_ADJUDICATION
    totals = [
        _total(adj, "submitted", step.billed_paise),
        _total(duco, "non-payable", step.non_payable_paise),
        _total(duco, "room-rent-deduction", step.room_rent_deduction_paise),
        _total(adj, "eligible", step.admissible_paise),
        _total(adj, "deductible", step.deductible_applied_paise),
        _total(adj, "copay", step.copay_paise),
        _total(duco, "cap-applied", step.cap_applied_paise),
        _total(duco, "independent-payable", step.independent_payable_paise),
        _total(duco, "balance-before", step.balance_before_paise),
        _total(adj, "benefit", step.paid_paise),
    ]
    extension = [fhir.Extension(url=fhir.EXT_CASHLESS, value_boolean=step.cashless)]
    if step.filing_deadline:
        extension.append(
            fhir.Extension(url=fhir.EXT_FILING_DEADLINE, value_date=step.filing_deadline)
        )
    paid = format_inr(step.paid_paise)
    pre_auth_ref = None
    if claim.use == "preauthorization":
        pre_auth_ref = backend.new_id(f"{schedule.insurer_id}-PA")
        if step.cashless:
            disposition = f"Cashless pre-authorization approved for {paid} (network hospital)"
        else:
            disposition = (
                f"Intimation registered: not cashless with this insurer; it will reimburse up "
                f"to {paid} under its own policy conditions"
            )
    else:
        disposition = f"Claim settled: {paid} payable"
    return _response(
        backend,
        schedule,
        claim,
        "complete",
        disposition,
        total=totals,
        extension=extension,
        pre_auth_ref=pre_auth_ref,
        process_note=[
            fhir.ProcessNote(number=n, text=reason) for n, reason in enumerate(step.reasons, 1)
        ],
    )


def _query(
    backend: InsurerBackend, schedule: PolicySchedule, claim: fhir.Claim, rule: FaultRule
) -> tuple[fhir.ClaimResponse, fhir.Communication]:
    comm = fhir.Communication(
        id=backend.new_id(f"{schedule.policy_id}-COMM"),
        category=[fhir.CodeableConcept.of(fhir.QUERY_REASON, "information-request")],
        subject=claim.patient,
        about=[fhir.Reference(reference=f"Claim/{claim.identifier[0].value}")],
        sent=backend.clock(),
        sender=_insurer_ref(schedule),
        recipient=[claim.provider],
        reason_code=[
            fhir.CodeableConcept.of(fhir.QUERY_REASON, d) for d in rule.requested_documents
        ],
        payload=[fhir.CommunicationPayload(content_string=rule.message)],
    )
    response = _pended(backend, schedule, claim, comm, f"Query raised: {rule.message}")
    return response, comm


def _pended(
    backend: InsurerBackend,
    schedule: PolicySchedule,
    claim: fhir.Claim,
    comm: fhir.Communication,
    disposition: str,
) -> fhir.ClaimResponse:
    return _response(
        backend,
        schedule,
        claim,
        "queued",
        disposition,
        contained=[comm],
        communication_request=[fhir.Reference(reference=f"#{comm.id}")],
    )


# --- App ---------------------------------------------------------------------------------


def create_app(
    scenario: InsurerScenario | str | None = "main",
    *,
    schedules: dict[str, PolicySchedule] | None = None,
    accumulators: dict[str, Accumulators] | None = None,
    timeout_mode: TimeoutMode = "raise",
    clock: Clock = _now,
) -> FastAPI:
    """The mock insurer app.

    `scenario` is an `InsurerScenario`, a name from `faults.SCENARIOS`, or None for no
    faults. `accumulators` seeds what each policy has used so far this year.
    `timeout_mode="raise"` (in-process) makes a TIMEOUT fault raise `httpx.ReadTimeout`
    straight to the caller; `"sleep"` (live server) stalls instead.
    """
    if scenario is None:
        scenario = InsurerScenario(name="no_faults")
    elif isinstance(scenario, str):
        scenario = load_scenario(scenario)
    backend = InsurerBackend(
        scenario, schedules or load_plan_schedules(), accumulators or {}, timeout_mode, clock
    )
    app = FastAPI(title="DuCO mock insurers (FHIR R4, NHCX-shaped)", version="0.1.0")
    app.state.backend = backend

    @app.exception_handler(RequestValidationError)
    async def _invalid(_: Request, exc: RequestValidationError) -> JSONResponse:
        return _outcome(422, "invalid", str(exc.errors()))

    def _schedule(policy_id: str) -> PolicySchedule | JSONResponse:
        if policy_id not in backend.schedules:
            return _outcome(404, "not-found", f"no insurer serves policy {policy_id}")
        return backend.schedules[policy_id]

    async def _gate(policy_id: str, op: Operation) -> tuple[JSONResponse | None, FaultRule | None]:
        """Apply the scenario's fault for this call: an early response, or a rule to honour."""
        rule = backend.next_fault(policy_id, op)
        if rule is None:
            return None, None
        match rule.kind:
            case FaultKind.TIMEOUT:
                if backend.timeout_mode == "raise":
                    raise httpx.ReadTimeout(f"injected timeout: {policy_id} {op}")
                await asyncio.sleep(backend.scenario.timeout_delay_s)
                return None, rule
            case FaultKind.SERVER_ERROR:
                return _outcome(rule.status_code, "transient", f"injected {rule.status_code}"), rule
            case FaultKind.RATE_LIMITED:
                response = _outcome(429, "throttled", "injected rate limit")
                response.headers["Retry-After"] = str(rule.retry_after_s)
                return response, rule
        return None, rule

    def _drop(body: dict, key: str, rule: FaultRule | None) -> dict:
        if rule is not None and rule.kind == FaultKind.MISSING_FIELD:
            body.pop(key, None)
        return body

    @app.post("/fhir/{policy_id}/CoverageEligibilityRequest")
    async def check_eligibility(
        policy_id: str, request: fhir.CoverageEligibilityRequest
    ) -> JSONResponse:
        schedule = _schedule(policy_id)
        if isinstance(schedule, JSONResponse):
            return schedule
        early, rule = await _gate(policy_id, Operation.ELIGIBILITY)
        if early:
            return early
        stale = rule is not None and rule.kind == FaultKind.STALE_ACCUMULATORS
        lapsed = rule is not None and rule.kind == FaultKind.NOT_IN_FORCE
        response = eligibility_response(backend, schedule, request, stale=stale, lapsed=lapsed)
        return _fhir(_drop(response.to_json(), "insurance", rule))

    @app.get("/fhir/{policy_id}/Organization/{provider_id}/$network-status")
    async def get_network_status(policy_id: str, provider_id: str) -> JSONResponse:
        schedule = _schedule(policy_id)
        if isinstance(schedule, JSONResponse):
            return schedule
        early, rule = await _gate(policy_id, Operation.NETWORK)
        if early:
            return early
        status = network_status(schedule, provider_id)
        params = fhir.Parameters(
            parameter=[
                fhir.Parameter(name="policy", value_string=policy_id),
                fhir.Parameter(name="provider", value_string=provider_id),
                fhir.Parameter(name="network-status", value_code=status.value),
                fhir.Parameter(
                    name="cashless-available",
                    value_boolean=status == NetworkStatus.IN_NETWORK,
                ),
            ]
        )
        return _fhir(_drop(params.to_json(), "parameter", rule))

    @app.post("/fhir/{policy_id}/Claim")
    async def submit_claim(policy_id: str, claim: fhir.Claim) -> JSONResponse:
        schedule = _schedule(policy_id)
        if isinstance(schedule, JSONResponse):
            return schedule
        op = Operation.CLAIM if claim.use == "claim" else Operation.PREAUTH
        early, rule = await _gate(policy_id, op)
        if early:
            return early
        key = (policy_id, claim.use, claim.identifier[0].value if claim.identifier else "")
        if not key[2]:
            return _outcome(422, "required", "Claim.identifier is required")
        stored = backend.claims.get(key)
        if stored is None:
            if rule is not None and rule.kind == FaultKind.QUERY:
                response, comm = _query(backend, schedule, claim, rule)
                stored = StoredClaim(claim, response, comm, tuple(rule.requested_documents))
                backend.queries[comm.id or ""] = key
            else:
                stored = StoredClaim(claim, adjudicate(backend, schedule, claim))
            backend.claims[key] = stored
        return _fhir(_drop(stored.response.to_json(), "outcome", rule))

    @app.post("/fhir/{policy_id}/Communication")
    async def reply_to_query(policy_id: str, reply: fhir.Communication) -> JSONResponse:
        schedule = _schedule(policy_id)
        if isinstance(schedule, JSONResponse):
            return schedule
        early, rule = await _gate(policy_id, Operation.COMMUNICATION)
        if early:
            return early
        query_ids = [
            r.reference.removeprefix("Communication/") for r in reply.in_response_to if r.reference
        ]
        key = next((backend.queries[q] for q in query_ids if q in backend.queries), None)
        if key is None or key[0] != policy_id:
            return _outcome(404, "not-found", f"no query {query_ids} open with {policy_id}")
        stored = backend.claims[key]
        if stored.query is not None:
            attached = {
                p.content_attachment.title
                for p in reply.payload
                if p.content_attachment and p.content_attachment.title
            }
            missing = [d for d in stored.requested if d not in attached]
            if missing:
                stored.response = _pended(
                    backend,
                    schedule,
                    stored.claim,
                    stored.query,
                    f"Query still open: please attach {', '.join(missing)}",
                )
            else:
                stored.response = adjudicate(backend, schedule, stored.claim)
                stored.query = None
        return _fhir(_drop(stored.response.to_json(), "outcome", rule))

    return app


def main(argv: list[str] | None = None) -> None:
    """Serve the mock insurers locally: `python -m duco.insurers.api [scenario] [port]`."""
    import uvicorn

    args = sys.argv[1:] if argv is None else argv
    scenario = args[0] if args else "main"
    port = int(args[1]) if len(args) > 1 else 8765
    uvicorn.run(create_app(scenario, timeout_mode="sleep"), host="127.0.0.1", port=port)


if __name__ == "__main__":
    main()
