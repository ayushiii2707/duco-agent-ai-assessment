"""Deterministic failure injection for the mock insurers.

A scenario lists fault rules ("PLAN-A's 1st eligibility call returns 503") and may add
seeded random faults. Each (policy, operation) pair has its own call counter, and the
random draw is seeded by (seed, policy, operation, call number), so the same scenario
always fails the same calls, whatever order the agent makes them in.
"""

import random
from enum import StrEnum
from typing import Annotated

from pydantic import AfterValidator, Field, model_validator

from duco.schemas import Contract

ANY_POLICY = "*"


class Operation(StrEnum):
    ELIGIBILITY = "eligibility"
    NETWORK = "network"
    PREAUTH = "preauth"
    CLAIM = "claim"
    COMMUNICATION = "communication"


class FaultKind(StrEnum):
    TIMEOUT = "timeout"
    """No answer in time. In-process the transport raises a timeout; a live server sleeps."""
    SERVER_ERROR = "server_error"
    """A 5xx with a FHIR OperationOutcome (503 unless the rule says otherwise)."""
    RATE_LIMITED = "rate_limited"
    """429 with a Retry-After header."""
    STALE_ACCUMULATORS = "stale_accumulators"
    """Eligibility answers from an old snapshot: start-of-scenario usage, old lastUpdated."""
    MISSING_FIELD = "missing_field"
    """A required element is dropped from an otherwise valid response."""
    QUERY = "query"
    """The insurer pends a pre-auth with a Communication asking for documents."""
    NOT_IN_FORCE = "not_in_force"
    """The policy has lapsed: eligibility answers inforce=false for everyone on it."""


_ONLY_FOR = {
    FaultKind.STALE_ACCUMULATORS: {Operation.ELIGIBILITY},
    FaultKind.QUERY: {Operation.PREAUTH},
}


def _probability(value: float) -> float:
    if not 0.0 <= value <= 1.0:
        raise ValueError("rate must be between 0 and 1")
    return value


class FaultRule(Contract):
    operation: Operation
    kind: FaultKind
    policy_id: str = ANY_POLICY
    calls: list[int] = Field(default_factory=list)
    """1-based call numbers for this (policy, operation) that fail; empty means every call."""
    status_code: int = 503
    """For SERVER_ERROR."""
    retry_after_s: int = 1
    """For RATE_LIMITED."""
    message: str = ""
    """For QUERY: the insurer's question."""
    requested_documents: list[str] = Field(default_factory=list)
    """For QUERY: doc_ids that answer it, e.g. ["mri_report"]."""

    @model_validator(mode="after")
    def _consistent(self) -> "FaultRule":
        allowed = _ONLY_FOR.get(self.kind)
        if allowed and self.operation not in allowed:
            raise ValueError(f"{self.kind} faults apply only to {sorted(allowed)}")
        if self.kind == FaultKind.SERVER_ERROR and not 500 <= self.status_code <= 599:
            raise ValueError("server_error needs a 5xx status_code")
        if self.kind == FaultKind.QUERY and not self.requested_documents:
            raise ValueError("a query fault must name the documents it asks for")
        return self

    def matches(self, policy_id: str, operation: Operation, call: int) -> bool:
        return (
            self.operation == operation
            and self.policy_id in (ANY_POLICY, policy_id)
            and (not self.calls or call in self.calls)
        )


TRANSIENT = [FaultKind.SERVER_ERROR, FaultKind.RATE_LIMITED, FaultKind.TIMEOUT]


class RandomFaults(Contract):
    """Seeded chaos: each call fails with probability `rate`, the same calls every run."""

    seed: int
    rate: Annotated[float, AfterValidator(_probability)]
    kinds: list[FaultKind] = Field(default_factory=lambda: list(TRANSIENT))
    operations: list[Operation] = Field(default_factory=lambda: list(Operation))

    @model_validator(mode="after")
    def _transient_only(self) -> "RandomFaults":
        if not self.kinds or any(k not in TRANSIENT for k in self.kinds):
            raise ValueError(f"random faults must be among {[str(k) for k in TRANSIENT]}")
        return self

    def draw(self, policy_id: str, operation: Operation, call: int) -> FaultRule | None:
        if operation not in self.operations:
            return None
        rng = random.Random(f"{self.seed}:{policy_id}:{operation}:{call}")
        if rng.random() >= self.rate:
            return None
        return FaultRule(operation=operation, kind=rng.choice(self.kinds), policy_id=policy_id)


class InsurerScenario(Contract):
    name: str
    description: str = ""
    rules: list[FaultRule] = Field(default_factory=list)
    """Checked in order; the first match wins, before any random fault."""
    random_faults: RandomFaults | None = None
    timeout_delay_s: float = 30.0
    """How long a live server stalls on a TIMEOUT fault."""

    def fault_for(self, policy_id: str, operation: Operation, call: int) -> FaultRule | None:
        rule = next((r for r in self.rules if r.matches(policy_id, operation, call)), None)
        if rule is None and self.random_faults is not None:
            rule = self.random_faults.draw(policy_id, operation, call)
        return rule


MRI_QUERY = FaultRule(
    operation=Operation.PREAUTH,
    kind=FaultKind.QUERY,
    policy_id="PLAN-B",
    calls=[1],
    message=(
        "Please share the MRI report supporting the diagnosis of ligament and meniscus "
        "tears before we register this intimation."
    ),
    requested_documents=["mri_report"],
)
"""PLAN §5.5: Insurer2 answers the first pre-auth submission with a query."""


def _scenario(name: str, description: str, *rules: FaultRule) -> InsurerScenario:
    return InsurerScenario(name=name, description=description, rules=list(rules))


SCENARIOS: dict[str, InsurerScenario] = {
    s.name: s
    for s in [
        _scenario("main", "The main case: Insurer2 queries the first pre-auth.", MRI_QUERY),
        _scenario("happy_path", "Every call succeeds and every pre-auth is approved."),
        _scenario(
            "insurer_503",
            "PLAN-A's first eligibility call returns 503; a retry recovers.",
            FaultRule(
                operation=Operation.ELIGIBILITY,
                kind=FaultKind.SERVER_ERROR,
                policy_id="PLAN-A",
                calls=[1],
            ),
            MRI_QUERY,
        ),
        _scenario(
            "single_policy",
            "PLAN-B has lapsed: eligibility says not in force, so only PLAN-A can pay.",
            FaultRule(
                operation=Operation.ELIGIBILITY, kind=FaultKind.NOT_IN_FORCE, policy_id="PLAN-B"
            ),
        ),
        _scenario(
            "insurer_outage",
            "PLAN-A eligibility always returns 503, so retries run out: human review.",
            FaultRule(
                operation=Operation.ELIGIBILITY, kind=FaultKind.SERVER_ERROR, policy_id="PLAN-A"
            ),
        ),
        _scenario(
            "rate_limited",
            "Both insurers rate-limit the first eligibility call with Retry-After.",
            FaultRule(
                operation=Operation.ELIGIBILITY,
                kind=FaultKind.RATE_LIMITED,
                calls=[1],
                retry_after_s=2,
            ),
        ),
        _scenario(
            "timeout",
            "PLAN-A's first pre-auth submission times out; resubmitting is idempotent.",
            FaultRule(
                operation=Operation.PREAUTH, kind=FaultKind.TIMEOUT, policy_id="PLAN-A", calls=[1]
            ),
        ),
        _scenario(
            "stale_accumulators",
            "PLAN-A first answers eligibility from an old snapshot; the agent re-queries.",
            FaultRule(
                operation=Operation.ELIGIBILITY,
                kind=FaultKind.STALE_ACCUMULATORS,
                policy_id="PLAN-A",
                calls=[1],
            ),
        ),
        _scenario(
            "missing_field",
            "PLAN-B's first eligibility response omits its insurance element.",
            FaultRule(
                operation=Operation.ELIGIBILITY,
                kind=FaultKind.MISSING_FIELD,
                policy_id="PLAN-B",
                calls=[1],
            ),
        ),
    ]
}


def load_scenario(name: str) -> InsurerScenario:
    try:
        return SCENARIOS[name]
    except KeyError:
        raise KeyError(f"unknown insurer scenario {name!r}; known: {sorted(SCENARIOS)}") from None
