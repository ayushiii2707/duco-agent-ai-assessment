"""Contracts shared by every module: perception, clinical, insurers, cob, graph and outputs.

Conventions that hold across this file:
- Money is integer paise (`Paise`): ₹1 = 100 paise. A float is rejected, never rounded.
- Percentages are `Decimal` (`Decimal("10")` means 10%). Only `duco.cob` applies them,
  with ROUND_HALF_UP to whole paise.
- Ids are plain strings: policies "PLAN-A"/"PLAN-B", people "priya-sen"/"aarav-sen".
- Every model forbids unknown fields, so a typo in a fixture or an LLM reply fails loudly.
- Models an LLM fills avoid numeric bounds in their JSON schema, so the schema stays valid for
  any strict structured-output mode; bounds are enforced by after-validators, which it omits.

Changing this file is a contract change: open a dedicated PR and update the fixtures with it.
"""

import operator
from datetime import date, datetime
from decimal import Decimal
from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, Strict, model_validator


def _non_negative(value: int) -> int:
    if value < 0:
        raise ValueError("amount must not be negative")
    return value


def _percent(value: Decimal) -> Decimal:
    if not Decimal(0) <= value <= Decimal(100):
        raise ValueError("percentage must be between 0 and 100")
    return value


def _unit_interval(value: float) -> float:
    if not 0.0 <= value <= 1.0:
        raise ValueError("confidence must be between 0 and 1")
    return value


Paise = Annotated[int, Strict(), AfterValidator(_non_negative)]
"""A non-negative amount in integer paise."""

Percent = Annotated[Decimal, AfterValidator(_percent)]
"""A percentage from 0 to 100, e.g. Decimal("20") for a 20% co-pay."""

Confidence = Annotated[float, AfterValidator(_unit_interval)]
"""0–1, set by deterministic checks (pass agreement, arithmetic), not LLM self-rating."""


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------


class DocumentKind(StrEnum):
    PT_INVOICE = "pt_invoice"
    MRI_REPORT = "mri_report"
    SURGEON_ESTIMATE = "surgeon_estimate"
    VOICE_TRANSCRIPT = "voice_transcript"


class Modality(StrEnum):
    IMAGE = "image"
    PDF = "pdf"
    TEXT = "text"


class CareSetting(StrEnum):
    OPD = "opd"
    INPATIENT = "inpatient"


class NetworkStatus(StrEnum):
    IN_NETWORK = "in_network"
    OUT_OF_NETWORK = "out_of_network"
    UNKNOWN = "unknown"


class Relationship(StrEnum):
    SELF = "self"
    SPOUSE = "spouse"
    CHILD = "child"
    PARENT = "parent"


class Position(StrEnum):
    FIRST = "first"
    SECOND = "second"


class LimitBasis(StrEnum):
    PER_EVENT = "per_event"
    PER_PERSON_YEAR = "per_person_year"
    PER_FAMILY_YEAR = "per_family_year"


class Framework(StrEnum):
    IRDAI = "irdai"
    NAIC_COMPARATOR = "naic_comparator"
    """US comparator only; always labelled as such in outputs."""


class Intent(StrEnum):
    PAYER_ORDER = "payer_order"
    OUT_OF_POCKET = "out_of_pocket"
    PREAUTH_LETTERS = "preauth_letters"
    COST_FLOW_VISUAL = "cost_flow_visual"
    AUDIO_BRIEFING = "audio_briefing"


class CodeSystem(StrEnum):
    ICD10CM = "icd10cm"
    WHO_ICD10 = "who_icd10"
    CPT = "cpt"


class LetterStatus(StrEnum):
    DRAFT = "draft"
    NEEDS_REVISION = "needs_revision"
    APPROVED = "approved"
    SUBMITTED = "submitted"
    QUERY_RAISED = "query_raised"
    ACCEPTED = "accepted"
    REJECTED = "rejected"


class Severity(StrEnum):
    ERROR = "error"
    WARNING = "warning"


class TraceEventType(StrEnum):
    NODE_ENTER = "node_enter"
    NODE_EXIT = "node_exit"
    TOOL_CALL = "tool_call"
    RETRY = "retry"
    DECISION = "decision"
    INTERRUPT = "interrupt"
    RESUME = "resume"
    ERROR = "error"


# ---------------------------------------------------------------------------
# Documents and extraction
# ---------------------------------------------------------------------------


class SourceDocument(Contract):
    doc_id: str
    kind: DocumentKind
    modality: Modality
    path: str
    """Repo-relative path, e.g. "inputs/mri_report.pdf"."""
    sha256: str | None = None
    page_count: int | None = None


class Region(Contract):
    """Bounding box in normalised image coordinates (0–1, origin top-left)."""

    x: float
    y: float
    width: float
    height: float


class Extracted[T](Contract):
    """One extracted value with the evidence that supports it."""

    value: T | None
    evidence_quote: str
    """Verbatim text from the source; empty only when `value` is None."""
    source: str
    """`doc_id` of the source document."""
    region: Region | None = None
    page: int | None = None
    """1-based page number, for PDFs."""
    confidence: Confidence = 0.0


class ExtractedLineItem(Contract):
    description: Extracted[str]
    amount_paise: Extracted[int]
    units: Extracted[int] | None = None
    dates_of_service: Extracted[list[date]] | None = None


class QuotedField(Contract):
    """One fact as a reading LLM call returns it, with the verbatim text that supports it."""

    name: str
    """e.g. patient_name, scan_date, study, injury_mechanism, or a structure for a finding."""
    value: str
    evidence_quote: str
    page: int | None = None


class QuotedLineItem(Contract):
    """A bill line exactly as printed. Code, not the model, turns the amount into paise."""

    description: str
    amount_text: str
    """As printed, e.g. "3,50,000"."""
    quantity_text: str | None = None
    dates_text: str | None = None
    evidence_quote: str


class DocumentReading(Contract):
    """Structured output of a document-reading LLM call. Every quote is checked by code.

    Lists rather than dicts: structured outputs cannot express free-form object keys.
    """

    fields: list[QuotedField] = Field(default_factory=list)
    line_items: list[QuotedLineItem] = Field(default_factory=list)
    total_text: str | None = None
    findings: list[QuotedField] = Field(default_factory=list)


class DocumentExtraction(Contract):
    """Everything read from one document, after both passes are reconciled."""

    doc_id: str
    kind: DocumentKind
    fields: dict[str, Extracted[str]] = Field(default_factory=dict)
    """Scalar facts keyed by name: patient_name, provider_name, planned_date (ISO), …"""
    line_items: list[ExtractedLineItem] = Field(default_factory=list)
    stated_total_paise: Extracted[int] | None = None
    findings: list[Extracted[str]] = Field(default_factory=list)
    """Clinical findings quoted verbatim (MRI findings and impression)."""
    passes_agree: bool = False
    """The field-guided and free-scan passes produced the same values."""
    arithmetic_ok: bool | None = None
    """Line items sum to the stated total; None when the document has no total."""
    confidence: Confidence = 0.0


# ---------------------------------------------------------------------------
# Clinical coding
# ---------------------------------------------------------------------------


class CodeAssignment(Contract):
    """A code chosen from the local tables, with the text that justifies it."""

    system: CodeSystem
    code: str
    description: str
    """Paraphrased; CPT descriptors are AMA-licensed and never copied."""
    line_id: str | None = None
    """The line item this code applies to; None for claim-level diagnoses."""
    evidence_quote: str
    source: str
    confidence: Confidence = 0.0
    rationale: str = ""


class CodeChoice(Contract):
    """The coding LLM's pick of one code, made only from the retrieved candidates."""

    system: CodeSystem
    code: str
    line_id: str | None = None
    evidence_quote: str
    """Verbatim text from the evidence shown to the model."""
    source: str
    rationale: str


class CodingDecision(Contract):
    """Structured output of the coding LLM call. Validated before any code is used."""

    choices: list[CodeChoice]
    needs_human_review: list[str] = Field(default_factory=list)
    """Choices the documents don't fully support, e.g. evaluation complexity not stated."""


# ---------------------------------------------------------------------------
# People, providers and claims
# ---------------------------------------------------------------------------


class Person(Contract):
    person_id: str
    full_name: str
    date_of_birth: date | None = None
    gender: str | None = None


class Membership(Contract):
    member_id: str
    """The insurer's member / card number."""
    person_id: str
    policy_id: str
    relationship: Relationship
    """Relationship to the policyholder."""


class Provider(Contract):
    provider_id: str
    name: str
    city: str
    network_status: dict[str, NetworkStatus] = Field(default_factory=dict)
    """Keyed by policy_id. Confirmed by the insurer API in fetch_coverage."""


class LineItem(Contract):
    line_id: str
    description: str
    cpt: str | None = None
    icd10cm: list[str] = Field(default_factory=list)
    who_icd10: list[str] = Field(default_factory=list)
    units: int = 1
    """Quantity as billed, e.g. 14 sessions. Time-based CPT units (97110 per 15 minutes)
    are derived by `duco.clinical.codes.time_based_units`, never stored here."""
    amount_paise: Paise
    """Line total with units already applied."""
    dates_of_service: list[date] = Field(default_factory=list)
    non_payable: bool = False
    """Excluded before the admissible amount (consumables and similar)."""


class ClaimCase(Contract):
    claim_id: str
    patient_id: str
    setting: CareSetting
    description: str
    planned_date: date | None = None
    """Planned admission date, for a claim not yet incurred."""
    service_dates: list[date] = Field(default_factory=list)
    length_of_stay_days: int | None = None
    room_category: str | None = None
    room_rent_per_day_paise: Paise | None = None
    line_items: list[LineItem]
    total_paise: Paise
    """As stated on the document. verify_extraction checks it equals the line-item sum."""
    provider: Provider
    source_doc_ids: list[str] = Field(default_factory=list)
    code_assignments: list[CodeAssignment] = Field(default_factory=list)

    @model_validator(mode="after")
    def _has_a_date(self) -> "ClaimCase":
        if self.planned_date is None and not self.service_dates:
            raise ValueError("a claim needs a planned_date or at least one service date")
        return self

    @property
    def line_items_total_paise(self) -> int:
        return sum(item.amount_paise for item in self.line_items)

    @property
    def processing_date(self) -> date:
        """Claims are settled in this order, which carries accumulators forward."""
        if self.service_dates:
            return min(self.service_dates)
        assert self.planned_date is not None
        return self.planned_date


# ---------------------------------------------------------------------------
# Policy schedules and accumulators
# ---------------------------------------------------------------------------


class Deductible(Contract):
    """Per policy year."""

    per_person_paise: Paise
    family_max_paise: Paise | None = None


class RoomRentCap(Contract):
    per_day_paise: Paise
    basis: str
    """How the cap is defined, e.g. "1% of sum insured per day"."""


class SubLimit(Contract):
    """Caps the admissible amount of a whole claim event that includes any of `cpt_codes`."""

    key: str
    description: str
    cpt_codes: list[str]
    limit_paise: Paise
    basis: LimitBasis


class OpdBenefit(Contract):
    key: str
    description: str
    cpt_codes: list[str]
    limit_paise: Paise
    basis: LimitBasis
    deductible_applies: bool
    copay_applies: bool
    draws_from_sum_insured: bool
    """False for a separate OPD wallet."""


class MultiplePoliciesClause(Contract):
    covers_amounts_disallowed_by_other_policy: bool
    settles_independently: bool
    wording: str


class ClaimFiling(Contract):
    pre_admission_intimation_hours: int
    reimbursement_filing_days: int
    """Counted from the last date of service."""


class PolicySchedule(Contract):
    """Policy terms served by the mock insurer. Every term here is an assumption."""

    policy_id: str
    policy_number: str
    insurer_id: str
    insurer_name: str
    plan_name: str
    policyholder_id: str
    members: list[Membership]
    policy_year_start: date
    policy_year_end: date
    sum_insured_paise: Paise
    floater: bool
    deductible: Deductible | None = None
    copay_percent: Percent
    room_rent_cap: RoomRentCap | None = None
    sub_limits: list[SubLimit] = Field(default_factory=list)
    opd_benefits: list[OpdBenefit] = Field(default_factory=list)
    network_provider_ids: list[str] = Field(default_factory=list)
    multiple_policies_clause: MultiplePoliciesClause
    claim_filing: ClaimFiling
    assumed: bool = True
    assumption_note: str

    def membership_for(self, person_id: str) -> Membership | None:
        return next((m for m in self.members if m.person_id == person_id), None)


class Accumulators(Contract):
    """What a policy has already applied this policy year. Values never decrease."""

    policy_id: str
    sum_insured_used_paise: Paise = 0
    deductible_met_paise: dict[str, Paise] = Field(default_factory=dict)
    """Keyed by person_id."""
    family_deductible_met_paise: Paise = 0
    benefit_used_paise: dict[str, Paise] = Field(default_factory=dict)
    """OPD limits and yearly sub-limits, keyed by `usage_key()`."""

    @staticmethod
    def usage_key(benefit_key: str, person_id: str | None) -> str:
        """`"opd_physiotherapy:priya-sen"` per person, `"opd_physiotherapy:family"` per family."""
        return f"{benefit_key}:{person_id or 'family'}"


class Coverage(Contract):
    """One policy as returned by the insurer API in fetch_coverage."""

    policy_id: str
    schedule: PolicySchedule
    accumulators: Accumulators
    eligible_person_ids: list[str]
    network_status: dict[str, NetworkStatus] = Field(default_factory=dict)
    """Keyed by provider_id."""
    fetched_at: datetime | None = None


# ---------------------------------------------------------------------------
# Settlement and strategies (produced only by duco.cob)
# ---------------------------------------------------------------------------


class SettlementStep(Contract):
    """One policy settling one claim, in IRDAI order (PLAN §2.3)."""

    policy_id: str
    position: Position
    billed_paise: Paise
    non_payable_paise: Paise = 0
    room_rent_deduction_paise: Paise = 0
    limit_key: str | None = None
    """The sub-limit or OPD limit that capped the admissible amount, if any."""
    admissible_paise: Paise
    deductible_applied_paise: Paise
    copay_paise: Paise
    cap_applied_paise: Paise = 0
    """Reduction from the sum-insured or wallet cap."""
    independent_payable_paise: Paise
    balance_before_paise: Paise
    """Unpaid balance when this policy settled."""
    paid_paise: Paise
    """First: independent payable. Second: min(balance, independent payable)."""
    cashless: bool
    filing_deadline: date | None = None
    """Reimbursement filing deadline under the assumed policy terms.

    None when cashless, or when the claim is planned and has no discharge date yet.
    """
    reasons: list[str] = Field(default_factory=list)


class Ordering(Contract):
    claim_id: str
    sequence: list[str]
    """policy_ids, first payer first."""
    framework: Framework = Framework.IRDAI
    label: str = ""


class Adjudication(Contract):
    """One claim settled under one ordering."""

    claim_id: str
    ordering: Ordering
    billed_paise: Paise
    steps: list[SettlementStep]
    total_paid_paise: Paise
    member_oop_paise: Paise
    upfront_cash_paise: Paise
    """Paid by the member at service or discharge, before any reimbursement."""
    accumulators_after: dict[str, Accumulators]
    """Keyed by policy_id."""


class StrategyResult(Contract):
    """One ordering per claim, simulated across all claims in date order."""

    strategy_id: str
    orderings: list[Ordering]
    adjudications: list[Adjudication]
    total_oop_paise: Paise
    upfront_cash_paise: Paise
    remaining_si_paise: dict[str, Paise]
    """Sum insured left per policy_id after every claim."""
    rank: int | None = None
    rank_reasons: list[str] = Field(default_factory=list)


class Recommendation(Contract):
    strategy_id: str
    headline: str
    reasons: list[str]
    tradeoffs: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Pre-authorization
# ---------------------------------------------------------------------------


class LetterSection(Contract):
    key: str
    title: str
    body: str


class ChecklistResult(Contract):
    item: str
    passed: bool
    detail: str = ""


class PreAuthLetter(Contract):
    policy_id: str
    claim_id: str
    sections: list[LetterSection]
    checklist_results: list[ChecklistResult] = Field(default_factory=list)
    status: LetterStatus = LetterStatus.DRAFT
    reference: str | None = None
    """Pre-auth reference returned by the insurer on submission."""
    pdf_path: str | None = None


class ReviewFinding(Contract):
    """One clinical statement in a drafted letter that the reviewer could not match to evidence."""

    section_key: str
    quote: str
    """The letter's sentence, copied verbatim; code drops a finding whose quote is not there."""
    problem: str
    evidence_quote: str = ""
    """Source text that contradicts the statement, verbatim; empty when nothing supports it."""


class LetterReview(Contract):
    """Structured output of the LLM clinical review of a pre-auth letter. Code checks quotes."""

    findings: list[ReviewFinding] = Field(default_factory=list)


class InsurerQuery(Contract):
    """An insurer's request for more information on a submitted pre-auth."""

    policy_id: str
    claim_id: str
    message: str
    requested_documents: list[str] = Field(default_factory=list)
    answered: bool = False
    query_id: str | None = None
    """The insurer's Communication id, which the reply must answer."""


class SubmissionStatus(StrEnum):
    PLANNED = "planned"
    """Shown to the person at the approval gate; nothing sent yet."""
    APPROVED = "approved"
    """The person approved it; it goes out when the claims before it are settled."""
    QUERIED = "queried"
    """The insurer asked for documents before deciding."""
    ACCEPTED = "accepted"
    """Settled (claim) or authorized (pre-auth). The amount is then checked against the
    engine's, and a difference goes to a person."""
    DENIED = "denied"


class InsurerSubmission(Contract):
    """One claim or pre-auth sent to one insurer, in the order the agent files them."""

    claim_id: str
    policy_id: str
    use: Literal["preauthorization", "claim"]
    position: Position
    payer_sequence: list[str]
    """The claim's payer order, first payer first."""
    attachments: list[str] = Field(default_factory=list)
    """doc_ids sent with it."""
    expected_paid_paise: Paise
    """What the settlement engine says this insurer pays under the chosen strategy."""
    status: SubmissionStatus = SubmissionStatus.PLANNED
    insurer_paid_paise: Paise | None = None
    """What the insurer settled or authorized."""
    reference: str | None = None
    disposition: str = ""


class ApprovalDecision(Contract):
    """A person's answer at the approval gate, given when the graph is resumed."""

    approved: bool
    approver: str = ""
    note: str = ""


class ReviewAction(StrEnum):
    STOP = "stop"
    """A person takes the case over; the agent settles and sends nothing more."""
    CONTINUE = "continue"
    """Apply the corrections and go back to the step that escalated."""


Corrections = dict[str, dict[str, str | int]]
"""doc_id → {field name or "stated_total_paise": value}: values a person read off the document."""


class ReviewAnswer(Contract):
    """A person's answer at human review, given when the graph is resumed."""

    action: ReviewAction
    corrections: Corrections = Field(default_factory=dict)
    reviewer: str = ""
    note: str = ""


# ---------------------------------------------------------------------------
# Agent state
# ---------------------------------------------------------------------------


class TaskPlan(Contract):
    """What the user asked for, from the transcript and query. Drives routing."""

    intents: list[Intent]
    people: list[str] = Field(default_factory=list)
    claims_mentioned: list[str] = Field(default_factory=list)
    briefing_languages: list[str] = Field(default_factory=lambda: ["en"])
    rationale: str = ""


class ValidationIssue(Contract):
    node: str
    check: str
    message: str
    severity: Severity = Severity.ERROR
    retryable: bool = True
    hint: str = ""
    """How to fix the input on retry."""


class TraceEvent(Contract):
    """One line of runs/<id>/trace.jsonl. `hash` chains each event to the previous one."""

    run_id: str
    seq: int
    ts: datetime
    event: TraceEventType
    node: str | None = None
    reason: str | None = None
    detail: dict[str, Any] = Field(default_factory=dict)
    prev_hash: str = ""
    hash: str = ""


class OutputArtifact(Contract):
    kind: str
    """breakdown | sankey | you_pay_bar | letter_pdf | audio_script | audio"""
    path: str
    description: str = ""
    language: str | None = None


def _merge_counts(left: dict[str, int], right: dict[str, int]) -> dict[str, int]:
    return {**left, **right}


class AgentState(Contract):
    """Shared LangGraph state. Nodes return partial updates.

    `trace` appends and `retries` merges; every other field is replaced by the node that
    returns it.
    """

    run_id: str
    user_query: str = ""
    task_plan: TaskPlan | None = None
    people: list[Person] = Field(default_factory=list)
    documents: list[SourceDocument] = Field(default_factory=list)
    extractions: dict[str, DocumentExtraction] = Field(default_factory=dict)
    """Keyed by doc_id."""
    cases: list[ClaimCase] = Field(default_factory=list)
    coverage: dict[str, Coverage] = Field(default_factory=dict)
    """Keyed by policy_id."""
    candidate_orderings: list[Ordering] = Field(default_factory=list)
    strategies: list[StrategyResult] = Field(default_factory=list)
    recommendation: Recommendation | None = None
    letters: list[PreAuthLetter] = Field(default_factory=list)
    queries: list[InsurerQuery] = Field(default_factory=list)
    approval: ApprovalDecision | None = None
    submissions: list[InsurerSubmission] = Field(default_factory=list)
    """In filing order: earlier dates of service first, first payer before second."""
    outputs: list[OutputArtifact] = Field(default_factory=list)
    validation_errors: list[ValidationIssue] = Field(default_factory=list)
    """Issues from the most recent verify step; empty means it passed."""
    failed_step: str | None = None
    """The producer whose check failed last; a person at human review sends the run back to it."""
    review: ReviewAnswer | None = None
    """The last answer at human review; None while unanswered or unreadable."""
    corrections: Corrections = Field(default_factory=dict)
    """Every value a person has confirmed, re-applied over any later re-read of the document."""
    retries: Annotated[dict[str, int], _merge_counts] = Field(default_factory=dict)
    """Retry count per loop, e.g. {"extract": 1}."""
    trace: Annotated[list[TraceEvent], operator.add] = Field(default_factory=list)
