"""Typed client for the mock insurer API, with retry and backoff.

The agent graph calls only this module. Every method returns a Pydantic model, amounts in
integer paise, and raises a typed `InsurerError` the graph can route on:

    client = InsurerClient.in_process("main")            # or InsurerClient(httpx.Client(...))
    coverage = client.fetch_coverage("PLAN-A", ["priya-sen", "aarav-sen"], ["PRV-HOSP-001"])
    status = client.network_status("PLAN-B", "PRV-HOSP-001")
    decision = client.submit_preauth(ClaimSubmission(case=surgery, policy_id="PLAN-A",
                                                      payer_sequence=["PLAN-A", "PLAN-B"]))
    if decision.status is DecisionStatus.QUERIED:
        decision = client.answer_query(decision, attachments=["mri_report"])

Retries: timeouts, 5xx, 429 (honouring Retry-After), unreadable responses and stale
accumulators are retried up to `RetryPolicy.max_attempts`; after that the error is raised
with `exhausted=True`. A rejection (other 4xx) is raised at once. Every attempt is recorded
as a `CallRecord` in `client.calls` and passed to `on_call`, ready for the run trace.
"""

import time
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from enum import StrEnum
from typing import Any, ClassVar, Literal, Self

import httpx
from pydantic import Field, ValidationError, model_validator
from tenacity import RetryCallState, Retrying, retry_if_exception, stop_after_attempt

from duco.insurers import fhir, load_plan_schedules
from duco.insurers import mapping as m
from duco.insurers.faults import InsurerScenario, Operation
from duco.schemas import (
    Accumulators,
    ClaimCase,
    Contract,
    Coverage,
    InsurerQuery,
    NetworkStatus,
    Paise,
    Position,
    SettlementStep,
    TraceEventType,
    ValidationIssue,
)

# --- Errors ------------------------------------------------------------------------------


class InsurerError(Exception):
    """Base of every client error. `retryable` says whether trying again can help."""

    kind: ClassVar[str] = "insurer_error"
    retryable: ClassVar[bool] = False

    def __init__(
        self,
        message: str,
        *,
        policy_id: str,
        operation: Operation,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.policy_id = policy_id
        self.operation = operation
        self.status_code = status_code
        self.attempts = 1
        self.exhausted = False
        """True when a retryable error outlasted every retry."""

    def to_issue(self, node: str) -> ValidationIssue:
        """The error as a routable issue, for `AgentState.validation_errors`."""
        hint = f"{self.policy_id} {self.operation} failed {self.attempts} time(s); " + (
            "retries are spent: escalate to human review" if self.exhausted else "retry"
        )
        return ValidationIssue(
            node=node,
            check=f"insurer_{self.kind}",
            message=f"{self.policy_id} {self.operation}: {self.message}",
            retryable=self.retryable and not self.exhausted,
            hint=hint if self.retryable else "fix the request; the insurer rejected it",
        )


class InsurerTimeout(InsurerError):
    kind = "timeout"
    retryable = True


class InsurerUnavailable(InsurerError):
    """A 5xx or a connection failure."""

    kind = "unavailable"
    retryable = True


class InsurerRateLimited(InsurerError):
    kind = "rate_limited"
    retryable = True

    def __init__(self, message: str, *, retry_after_s: float, **kw: Any) -> None:
        super().__init__(message, **kw)
        self.retry_after_s = retry_after_s


class InsurerResponseInvalid(InsurerError):
    """The response was not the FHIR resource we expected (e.g. a required field missing)."""

    kind = "response_invalid"
    retryable = True


class InsurerStaleData(InsurerError):
    """Accumulators older than `RetryPolicy.max_staleness`; re-querying may get fresh ones."""

    kind = "stale_data"
    retryable = True


class InsurerRejected(InsurerError):
    """A 4xx other than 429: the request itself is wrong. Not retried."""

    kind = "rejected"
    retryable = False


# --- Results -----------------------------------------------------------------------------


class RetryPolicy(Contract):
    max_attempts: int = 3
    base_delay_s: float = 0.5
    max_delay_s: float = 8.0
    max_staleness: timedelta = timedelta(hours=24)


class CallRecord(Contract):
    """One HTTP attempt. `trace_event`/`trace_reason`/`trace_detail` feed the run trace."""

    operation: Operation
    policy_id: str
    attempt: int
    outcome: Literal["ok", "retry", "failed"]
    status_code: int | None = None
    error: str | None = None
    """The `InsurerError.kind`, when the attempt failed."""
    message: str = ""
    wait_s: float = 0.0
    """Backoff before the next attempt, when retrying."""

    @property
    def trace_event(self) -> TraceEventType:
        return {
            "ok": TraceEventType.TOOL_CALL,
            "retry": TraceEventType.RETRY,
            "failed": TraceEventType.ERROR,
        }[self.outcome]

    @property
    def trace_reason(self) -> str:
        base = f"insurer {self.policy_id} {self.operation} attempt {self.attempt}"
        if self.outcome == "ok":
            return f"{base}: ok"
        if self.outcome == "retry":
            return f"{base}: {self.error}; retrying in {self.wait_s:g}s"
        return f"{base}: {self.error}; giving up"

    def trace_detail(self) -> dict[str, Any]:
        return self.model_dump(mode="json", exclude_none=True)


class EligibilityResult(Contract):
    policy_id: str
    person_id: str
    eligible: bool
    member_id: str | None = None
    disposition: str = ""
    accumulators: Accumulators
    """This person's view: their own deductible plus the policy-wide amounts."""
    sum_insured_remaining_paise: Paise
    network_status: NetworkStatus | None = None
    """For the facility asked about, if any."""
    last_updated: datetime


class NetworkResult(Contract):
    policy_id: str
    provider_id: str
    status: NetworkStatus
    cashless_available: bool
    """In network: a planned admission can be cashless. Otherwise reimbursement only."""


class ClaimSubmission(Contract):
    """What to send one insurer: a claim, its place in the payer order, and attachments."""

    case: ClaimCase
    policy_id: str
    payer_sequence: list[str]
    """The ordering being claimed, first payer first; must include `policy_id`."""
    prior_payer_paid_paise: Paise | None = None
    """Required when `policy_id` is second: what the first insurer paid or approved."""
    attachments: list[str] = Field(default_factory=list)
    """doc_ids sent with the claim, e.g. ["surgeon_estimate", "mri_report"]."""

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.policy_id not in self.payer_sequence:
            raise ValueError(f"{self.policy_id} is not in payer_sequence {self.payer_sequence}")
        if self.position == Position.SECOND and self.prior_payer_paid_paise is None:
            raise ValueError("the second insurer needs prior_payer_paid_paise")
        return self

    @property
    def position(self) -> Position:
        return Position.FIRST if self.payer_sequence[0] == self.policy_id else Position.SECOND


class DecisionStatus(StrEnum):
    APPROVED = "approved"
    """Authorized (pre-auth) or settled (claim). Not cashless unless `cashless` is True."""
    QUERIED = "queried"
    """Pended: the insurer asks for documents. Answer with `answer_query`."""
    DENIED = "denied"


class InsurerAdjudication(Contract):
    """The insurer's own settlement, to cross-check against `duco.cob`."""

    billed_paise: Paise
    non_payable_paise: Paise
    room_rent_deduction_paise: Paise
    admissible_paise: Paise
    deductible_applied_paise: Paise
    copay_paise: Paise
    cap_applied_paise: Paise
    independent_payable_paise: Paise
    balance_before_paise: Paise
    paid_paise: Paise


class ClaimDecision(Contract):
    policy_id: str
    claim_id: str
    use: Literal["preauthorization", "claim"]
    status: DecisionStatus
    disposition: str
    reference: str | None = None
    """Pre-auth reference, when approved."""
    cashless: bool = False
    adjudication: InsurerAdjudication | None = None
    reasons: list[str] = Field(default_factory=list)
    filing_deadline: date | None = None
    query: InsurerQuery | None = None
    query_id: str | None = None
    """The insurer's Communication id; `answer_query` replies to it."""
    errors: list[str] = Field(default_factory=list)

    def discrepancies(self, step: SettlementStep) -> list[str]:
        """Where the insurer's adjudication differs from the engine's step; [] if it agrees."""
        if self.adjudication is None:
            return ["insurer returned no adjudication"]
        theirs = self.adjudication.model_dump()
        ours = step.model_dump()
        diffs = [
            f"{field}: insurer {theirs[field]} paise, engine {ours[field]} paise"
            for field in theirs
            if theirs[field] != ours[field]
        ]
        if self.cashless != step.cashless:
            diffs.append(f"cashless: insurer {self.cashless}, engine {step.cashless}")
        return diffs


# --- Client ------------------------------------------------------------------------------

_TOTALS = {
    "submitted": "billed_paise",
    "non-payable": "non_payable_paise",
    "room-rent-deduction": "room_rent_deduction_paise",
    "eligible": "admissible_paise",
    "deductible": "deductible_applied_paise",
    "copay": "copay_paise",
    "cap-applied": "cap_applied_paise",
    "independent-payable": "independent_payable_paise",
    "balance-before": "balance_before_paise",
    "benefit": "paid_paise",
}


def _retry_after(response: httpx.Response) -> float:
    try:
        return max(float(response.headers.get("Retry-After", "1")), 0.0)
    except ValueError:
        return 1.0


def _diagnostics(response: httpx.Response) -> str:
    try:
        outcome = fhir.OperationOutcome.model_validate(response.json())
        return "; ".join(i.diagnostics or i.code for i in outcome.issue)
    except (ValueError, ValidationError):
        return response.text[:200]


class InsurerClient:
    """Sync client for both mock insurers. Pass any `httpx.Client` whose base URL serves
    the API: a live `httpx.Client(base_url=...)`, or FastAPI's in-process `TestClient`."""

    def __init__(
        self,
        http: httpx.Client,
        *,
        retry: RetryPolicy | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        on_call: Callable[[CallRecord], None] | None = None,
    ) -> None:
        self.http = http
        self.retry = retry or RetryPolicy()
        self._sleep = sleep
        self._clock = clock
        self._on_call = on_call
        self.calls: list[CallRecord] = []
        self.schedules = load_plan_schedules()

    @classmethod
    def in_process(
        cls, scenario: InsurerScenario | str | None = "main", **kwargs: Any
    ) -> "InsurerClient":
        """A client wired to a fresh in-process mock insurer: no network, no sleeping."""
        from fastapi.testclient import TestClient

        from duco.insurers.api import create_app

        kwargs.setdefault("sleep", lambda _: None)
        app_kwargs = {k: kwargs.pop(k) for k in ("accumulators", "schedules") if k in kwargs}
        return cls(TestClient(create_app(scenario, **app_kwargs)), **kwargs)

    # --- Public operations -------------------------------------------------------------

    def check_eligibility(
        self,
        policy_id: str,
        person_id: str,
        *,
        service_date: date | None = None,
        provider_id: str | None = None,
    ) -> EligibilityResult:
        request = fhir.CoverageEligibilityRequest(
            purpose=["validation", "benefits"],
            patient=m.patient_ref(person_id),
            serviced_date=service_date,
            created=self._clock(),
            insurer=fhir.Reference(reference=f"Organization/{policy_id}"),
            facility=fhir.Reference(reference=f"Organization/{provider_id}")
            if provider_id
            else None,
            insurance=[fhir.EligibilityRequestInsurance(coverage=m.coverage_ref(policy_id))],
        )

        def parse(body: Any) -> EligibilityResult:
            response = fhir.CoverageEligibilityResponse.model_validate(body)
            result = self._eligibility(policy_id, person_id, response)
            if self._clock() - result.last_updated > self.retry.max_staleness:
                raise InsurerStaleData(
                    f"accumulators last updated {result.last_updated.isoformat()}",
                    policy_id=policy_id,
                    operation=Operation.ELIGIBILITY,
                )
            return result

        return self._call(
            Operation.ELIGIBILITY,
            policy_id,
            "POST",
            f"/fhir/{policy_id}/CoverageEligibilityRequest",
            request.to_json(),
            parse,
        )

    def network_status(self, policy_id: str, provider_id: str) -> NetworkResult:
        def parse(body: Any) -> NetworkResult:
            params = fhir.Parameters.model_validate(body)
            status, cashless = params.get("network-status"), params.get("cashless-available")
            if status is None or status.value_code is None or cashless is None:
                raise ValueError("network-status and cashless-available are required")
            return NetworkResult(
                policy_id=policy_id,
                provider_id=provider_id,
                status=NetworkStatus(status.value_code),
                cashless_available=bool(cashless.value_boolean),
            )

        return self._call(
            Operation.NETWORK,
            policy_id,
            "GET",
            f"/fhir/{policy_id}/Organization/{provider_id}/$network-status",
            None,
            parse,
        )

    def fetch_coverage(
        self,
        policy_id: str,
        person_ids: list[str],
        provider_ids: list[str],
        *,
        service_date: date | None = None,
    ) -> Coverage:
        """Eligibility for each person plus network status for each provider, as `Coverage`.

        The schedule comes from the same plan JSON the insurer serves.
        """
        results = [
            self.check_eligibility(policy_id, p, service_date=service_date) for p in person_ids
        ]
        merged = Accumulators(policy_id=policy_id)
        for r in results:
            merged = merged.model_copy(
                update={
                    "sum_insured_used_paise": max(
                        merged.sum_insured_used_paise, r.accumulators.sum_insured_used_paise
                    ),
                    "family_deductible_met_paise": max(
                        merged.family_deductible_met_paise,
                        r.accumulators.family_deductible_met_paise,
                    ),
                    "deductible_met_paise": merged.deductible_met_paise
                    | r.accumulators.deductible_met_paise,
                    "benefit_used_paise": merged.benefit_used_paise
                    | r.accumulators.benefit_used_paise,
                }
            )
        return Coverage(
            policy_id=policy_id,
            schedule=self.schedules[policy_id],
            accumulators=merged,
            eligible_person_ids=[r.person_id for r in results if r.eligible],
            network_status={p: self.network_status(policy_id, p).status for p in provider_ids},
            fetched_at=min((r.last_updated for r in results), default=self._clock()),
        )

    def submit_preauth(self, submission: ClaimSubmission) -> ClaimDecision:
        """Cashless request (first, network insurer) or intimation (other insurer)."""
        return self._submit(submission, "preauthorization")

    def submit_claim(self, submission: ClaimSubmission) -> ClaimDecision:
        """A reimbursement claim; settling it credits the insurer's accumulators."""
        return self._submit(submission, "claim")

    def answer_query(
        self, decision: ClaimDecision, *, attachments: list[str], message: str = ""
    ) -> ClaimDecision:
        """Reply to a pended pre-auth with the requested documents."""
        if decision.status != DecisionStatus.QUERIED or decision.query_id is None:
            raise ValueError(f"{decision.claim_id} has no open query with {decision.policy_id}")
        payload = [fhir.CommunicationPayload(content_string=message)] if message else []
        payload += [
            fhir.CommunicationPayload(content_attachment=fhir.Attachment(title=doc))
            for doc in attachments
        ]
        reply = fhir.Communication(
            about=[fhir.Reference(reference=f"Claim/{decision.claim_id}")],
            in_response_to=[fhir.Reference(reference=f"Communication/{decision.query_id}")],
            sent=self._clock(),
            sender=fhir.Reference(display="Treating hospital, on the member's behalf"),
            recipient=[fhir.Reference(reference=f"Organization/{decision.policy_id}")],
            payload=payload,
        )
        return self._call(
            Operation.COMMUNICATION,
            decision.policy_id,
            "POST",
            f"/fhir/{decision.policy_id}/Communication",
            reply.to_json(),
            lambda body: self._decision(decision.policy_id, body),
        )

    # --- Internals ---------------------------------------------------------------------

    def _submit(
        self, submission: ClaimSubmission, use: Literal["preauthorization", "claim"]
    ) -> ClaimDecision:
        pid = submission.policy_id
        claim = m.claim_from_case(
            submission.case,
            policy_id=pid,
            payer_sequence=submission.payer_sequence,
            use=use,
            created=self._clock(),
            insurer_display=self.schedules[pid].insurer_name if pid in self.schedules else None,
            prior_payer_paid_paise=submission.prior_payer_paid_paise,
            attachments=submission.attachments,
        )
        return self._call(
            Operation.PREAUTH if use == "preauthorization" else Operation.CLAIM,
            pid,
            "POST",
            f"/fhir/{pid}/Claim",
            claim.to_json(),
            lambda body: self._decision(pid, body),
        )

    def _call[T](
        self,
        operation: Operation,
        policy_id: str,
        method: str,
        url: str,
        body: dict | None,
        parse: Callable[[Any], T],
    ) -> T:
        attempt_no = 0

        def once() -> T:
            nonlocal attempt_no
            attempt_no += 1
            status, result = self._once(operation, policy_id, method, url, body, parse)
            self._record(operation, policy_id, attempt_no, "ok", status_code=status)
            return result

        def before_sleep(state: RetryCallState) -> None:
            exc = state.outcome.exception() if state.outcome else None
            assert isinstance(exc, InsurerError)
            wait = state.next_action.sleep if state.next_action else 0.0
            self._record(
                operation,
                policy_id,
                attempt_no,
                "retry",
                status_code=exc.status_code,
                error=exc.kind,
                message=exc.message,
                wait_s=wait,
            )

        retrying = Retrying(
            stop=stop_after_attempt(self.retry.max_attempts),
            wait=self._wait,
            retry=retry_if_exception(lambda e: isinstance(e, InsurerError) and e.retryable),
            sleep=self._sleep,
            before_sleep=before_sleep,
            reraise=True,
        )
        try:
            return retrying(once)
        except InsurerError as exc:
            exc.attempts = attempt_no
            exc.exhausted = exc.retryable
            self._record(
                operation,
                policy_id,
                attempt_no,
                "failed",
                status_code=exc.status_code,
                error=exc.kind,
                message=exc.message,
            )
            raise

    def _once[T](
        self,
        operation: Operation,
        policy_id: str,
        method: str,
        url: str,
        body: dict | None,
        parse: Callable[[Any], T],
    ) -> tuple[int, T]:
        ctx: dict[str, Any] = {"policy_id": policy_id, "operation": operation}
        try:
            response = self.http.request(method, url, json=body)
        except httpx.TimeoutException as exc:
            raise InsurerTimeout(str(exc) or "timed out", **ctx) from exc
        except httpx.TransportError as exc:
            raise InsurerUnavailable(f"transport error: {exc}", **ctx) from exc

        code = response.status_code
        ctx["status_code"] = code
        if code == 429:
            raise InsurerRateLimited(
                _diagnostics(response), retry_after_s=_retry_after(response), **ctx
            )
        if code in (408, 504):
            raise InsurerTimeout(_diagnostics(response), **ctx)
        if code >= 500:
            raise InsurerUnavailable(_diagnostics(response), **ctx)
        if code >= 400:
            raise InsurerRejected(_diagnostics(response), **ctx)
        try:
            return code, parse(response.json())
        except InsurerError:
            raise
        except (ValidationError, ValueError, KeyError) as exc:
            raise InsurerResponseInvalid(f"unreadable response: {exc}", **ctx) from exc

    def _wait(self, state: RetryCallState) -> float:
        backoff = self.retry.base_delay_s * 2 ** (state.attempt_number - 1)
        exc = state.outcome.exception() if state.outcome else None
        if isinstance(exc, InsurerRateLimited):
            backoff = max(backoff, exc.retry_after_s)
        return min(backoff, self.retry.max_delay_s)

    def _record(self, operation: Operation, policy_id: str, attempt: int, outcome: str, **kw):
        record = CallRecord(
            operation=operation, policy_id=policy_id, attempt=attempt, outcome=outcome, **kw
        )
        self.calls.append(record)
        if self._on_call:
            self._on_call(record)

    def _eligibility(
        self, policy_id: str, person_id: str, response: fhir.CoverageEligibilityResponse
    ) -> EligibilityResult:
        if response.meta is None or response.meta.last_updated is None:
            raise ValueError("meta.lastUpdated is required")
        insurance = next((i for i in response.insurance if i.coverage.id == policy_id), None)
        if insurance is None:
            raise ValueError(f"no insurance entry for {policy_id}")

        acc: dict[str, Any] = {"policy_id": policy_id, "benefit_used_paise": {}}
        si_allowed = si_used = 0
        network = None
        for item in insurance.item:
            category = item.category.code(fhir.BENEFIT_CATEGORY)
            if category == "inpatient" and item.network is not None:
                network = NetworkStatus.IN_NETWORK if item.network else NetworkStatus.OUT_OF_NETWORK
            for benefit in item.benefit:
                code = benefit.type.code(fhir.BENEFIT_TYPE)
                used = m.to_paise(benefit.used_money) if benefit.used_money else None
                if code == "sum-insured" and benefit.allowed_money:
                    si_allowed, si_used = m.to_paise(benefit.allowed_money), used or 0
                    acc["sum_insured_used_paise"] = si_used
                elif code == "deductible-person":
                    acc["deductible_met_paise"] = {person_id: used or 0}
                elif code == "deductible-family":
                    acc["family_deductible_met_paise"] = used or 0
                elif code and ":" in code and used is not None:
                    acc["benefit_used_paise"][code] = used

        schedule = self.schedules.get(policy_id)
        member = schedule.membership_for(person_id) if schedule else None
        return EligibilityResult(
            policy_id=policy_id,
            person_id=person_id,
            eligible=insurance.inforce,
            member_id=member.member_id if member and insurance.inforce else None,
            disposition=response.disposition or "",
            accumulators=Accumulators.model_validate(acc),
            sum_insured_remaining_paise=max(si_allowed - si_used, 0),
            network_status=network,
            last_updated=response.meta.last_updated,
        )

    def _decision(self, policy_id: str, body: Any) -> ClaimDecision:
        response = fhir.ClaimResponse.model_validate(body)
        claim_id = response.identifier[0].value if response.identifier else ""
        use = response.use
        if use == "predetermination":
            raise ValueError("predetermination responses are not expected")

        if response.outcome == "error":
            return ClaimDecision(
                policy_id=policy_id,
                claim_id=claim_id,
                use=use,
                status=DecisionStatus.DENIED,
                disposition=response.disposition or "",
                errors=[e.code.code() or e.code.text or "" for e in response.error],
            )

        if response.outcome == "queued":
            comm = response.contained[0] if response.contained else None
            if comm is None or comm.id is None:
                raise ValueError("a queued response must contain the insurer's Communication")
            return ClaimDecision(
                policy_id=policy_id,
                claim_id=claim_id,
                use=use,
                status=DecisionStatus.QUERIED,
                disposition=response.disposition or "",
                query_id=comm.id,
                query=InsurerQuery(
                    policy_id=policy_id,
                    claim_id=claim_id,
                    message=" ".join(p.content_string for p in comm.payload if p.content_string),
                    requested_documents=[
                        c for r in comm.reason_code if (c := r.code(fhir.QUERY_REASON))
                    ],
                ),
            )

        totals = {
            t.category.code(): m.to_paise(t.amount) for t in response.total if t.category.code()
        }
        cashless = response.extension_value(fhir.EXT_CASHLESS)
        deadline = response.extension_value(fhir.EXT_FILING_DEADLINE)
        return ClaimDecision(
            policy_id=policy_id,
            claim_id=claim_id,
            use=use,
            status=DecisionStatus.APPROVED,
            disposition=response.disposition or "",
            reference=response.pre_auth_ref,
            cashless=bool(cashless and cashless.value_boolean),
            adjudication=InsurerAdjudication(
                **{field: totals[code] for code, field in _TOTALS.items()}
            ),
            reasons=[note.text for note in response.process_note],
            filing_deadline=deadline.value_date if deadline else None,
        )
