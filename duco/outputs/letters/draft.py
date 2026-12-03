"""Pre-authorization letters, one per insurer, drafted from validated state only.

The letter follows the IRDAI cashless request (Part C) and PLAN.md §5.6: both policies'
identifiers, each insurer's role, CPT and ICD-10 codes, the injury, the MRI findings quoted
verbatim, medical necessity, the planned admission and an itemised estimate.

No model writes any of it. Amounts come from the settlement engine, regulation text from
the compliance registry, clinical text from the readers' verified quotes. Anything the
documents do not state is printed as a placeholder for the surgeon, never filled in.
"""

from dataclasses import dataclass, field
from datetime import date, timedelta

from duco.clinical.codes import lookup
from duco.cob.money import format_inr
from duco.compliance.regulations import cite
from duco.schemas import (
    Adjudication,
    AgentState,
    CareSetting,
    ClaimCase,
    CodeSystem,
    Coverage,
    Extracted,
    LetterSection,
    Membership,
    NetworkStatus,
    PreAuthLetter,
    SettlementStep,
)

SURGEON = "[to be completed by treating surgeon]"
FICTIONAL = "All names, policy numbers and providers in this letter are fictional test data."
PIVOT_CUES = ("football", "twisting", "pivot", "cricket", "basketball", "kabaddi", "badminton")
EXAM_ITEMS = ("Lachman test", "Pivot-shift test", "Effusion and range of motion")


@dataclass(frozen=True)
class PolicyRole:
    coverage: Coverage
    member: Membership | None
    step: SettlementStep

    @property
    def schedule(self):
        return self.coverage.schedule

    @property
    def insurer(self) -> str:
        return self.coverage.schedule.insurer_name

    def describe(self) -> str:
        member = f", member ID {self.member.member_id}" if self.member else ""
        schedule = self.schedule
        return f"{self.insurer}, {schedule.plan_name}, policy {schedule.policy_number}{member}"


@dataclass(frozen=True)
class LetterContext:
    case: ClaimCase
    patient: str
    roles: list[PolicyRole]
    """In settlement order: the policyholder's chosen primary insurer first."""
    adjudication: Adjudication
    strategy_id: str
    findings: list[Extracted[str]] = field(default_factory=list)
    """MRI findings and impression, quoted verbatim by the PDF reader."""
    mri_fields: dict[str, Extracted[str]] = field(default_factory=dict)
    treating_doctor: str | None = None
    today: date = field(default_factory=date.today)

    def role(self, policy_id: str) -> PolicyRole:
        return next(r for r in self.roles if r.coverage.policy_id == policy_id)

    def fact(self, name: str) -> str | None:
        item = self.mri_fields.get(name)
        return item.value if item and item.value else None


def _recommended(state: AgentState):
    if not state.strategies:
        raise ValueError("no settled strategies to write a letter from")
    wanted = state.recommendation.strategy_id if state.recommendation else None
    for strategy in state.strategies:
        if strategy.strategy_id == wanted:
            return strategy
    return min(state.strategies, key=lambda s: (s.rank is None, s.rank or 0))


def _person(state: AgentState, person_id: str) -> str:
    person = next((p for p in state.people if p.person_id == person_id), None)
    return person.full_name if person else person_id.replace("-", " ").title()


def build_context(state: AgentState, claim_id: str, *, today: date | None = None) -> LetterContext:
    case = next((c for c in state.cases if c.claim_id == claim_id), None)
    if case is None:
        raise ValueError(f"unknown claim {claim_id}")
    if case.setting is not CareSetting.INPATIENT or case.planned_date is None:
        raise ValueError(f"{claim_id}: pre-authorization is only for a planned admission")
    strategy = _recommended(state)
    adjudication = next(a for a in strategy.adjudications if a.claim_id == claim_id)
    roles = [
        PolicyRole(
            coverage=state.coverage[step.policy_id],
            member=state.coverage[step.policy_id].schedule.membership_for(case.patient_id),
            step=step,
        )
        for step in adjudication.steps
    ]
    mri = state.extractions.get("mri_report")
    estimate = state.extractions.get("surgeon_estimate")
    doctor = estimate.fields.get("treating_doctor") if estimate else None
    return LetterContext(
        case=case,
        patient=_person(state, case.patient_id),
        roles=roles,
        adjudication=adjudication,
        strategy_id=strategy.strategy_id,
        findings=list(mri.findings) if mri else [],
        mri_fields=dict(mri.fields) if mri else {},
        treating_doctor=doctor.value if doctor and doctor.value else None,
        today=today or date.today(),
    )


def _d(day: date) -> str:
    return day.strftime("%d/%m/%Y")


def _code_line(system: CodeSystem, code: str) -> str:
    entry = lookup(system, code)
    return f"{code}: {entry.title}" if entry else code


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------


def _request(ctx: LetterContext, role: PolicyRole, cashless: bool) -> str:
    case = ctx.case
    if cashless:
        subject = f"Request for cashless pre-authorization: planned admission of {ctx.patient}"
        ask = (
            "We request cashless authorization for the planned admission below. The details "
            "follow the IRDAI cashless request form (Part C)."
        )
    else:
        subject = f"Pre-admission intimation and balance claim: {ctx.patient}"
        ask = (
            "We give notice of the planned admission below and ask you to settle the balance "
            "left after the primary insurer, under your policy conditions."
        )
    return "\n".join(
        [
            f"To: {role.insurer}, health claims (cashless desk / TPA)",
            f"From: {case.provider.name}, {case.provider.city}",
            f"Date: {_d(ctx.today)}",
            f"Subject: {subject}",
            "",
            ask,
        ]
    )


def _patient_policies(ctx: LetterContext, role: PolicyRole) -> str:
    lines = [f"- Patient: {ctx.patient}"]
    for other in ctx.roles:
        tag = "This policy" if other is role else "Other policy"
        relation = f" (insured as {other.member.relationship.value})" if other.member else ""
        lines.append(f"- {tag}: {other.describe()}{relation}")
    return "\n".join(lines)


def _other_insurance(ctx: LetterContext, role: PolicyRole) -> str:
    first, *rest = ctx.roles
    adj = ctx.adjudication
    lines = [
        f"The patient is covered by {len(ctx.roles)} policies. For this claim the policyholder "
        f"has chosen {first.insurer} (policy {first.schedule.policy_number}) as the primary "
        "insurer.",
        "",
        f"On the choice of primary insurer and the balance: {cite('HI-18a')}.",
        "",
    ]
    for other in rest:
        lines.append(
            f"{other.insurer} (policy {other.schedule.policy_number}) is asked to settle the "
            "balance as per its policy conditions. The primary insurer's settlement advice will "
            "be sent to it once available."
        )
    how = "cashless" if first.step.cashless else "by reimbursement"
    lines += [
        "",
        "Expected settlement, computed under the assumed policy terms listed below "
        "(the insurer's own adjudication governs):",
        f"- {first.insurer} (primary): {format_inr(first.step.paid_paise)}, {how}",
    ]
    for other in rest:
        lines.append(
            f"- {other.insurer} (balance of {format_inr(other.step.balance_before_paise)}): "
            f"{format_inr(other.step.paid_paise)}, by reimbursement"
        )
    lines.append(f"- Patient: {format_inr(adj.member_oop_paise)}")
    if role is not first:
        lines += [
            "",
            f"You are the second insurer for this claim. Please register this intimation now, "
            f"so that the balance claim can be settled once {first.insurer}'s settlement advice "
            "is submitted.",
        ]
    return "\n".join(lines)


def _hospital(ctx: LetterContext, role: PolicyRole) -> str:
    provider = ctx.case.provider
    status = role.coverage.network_status.get(provider.provider_id, NetworkStatus.UNKNOWN)
    network = {
        NetworkStatus.IN_NETWORK: "in your network (cashless available)",
        NetworkStatus.OUT_OF_NETWORK: "not in your network (reimbursement)",
    }.get(status, "network status not confirmed")
    return "\n".join(
        [
            f"- Hospital: {provider.name}, {provider.city} ({provider.provider_id}), {network}",
            f"- Treating surgeon: {ctx.treating_doctor or SURGEON}",
            f"- Surgeon's registration number: {SURGEON}",
        ]
    )


def _codes(ctx: LetterContext) -> str:
    lines = []
    for item in ctx.case.line_items:
        lines.append(
            f"- Procedure: CPT {_code_line(CodeSystem.CPT, item.cpt)}"
            if item.cpt
            else f"- Procedure: {item.description} (CPT {SURGEON})"
        )
        for code in item.icd10cm:
            lines.append(f"  - Diagnosis, ICD-10-CM {_code_line(CodeSystem.ICD10CM, code)}")
        for code in item.who_icd10:
            lines.append(f"  - Diagnosis, WHO ICD-10 {_code_line(CodeSystem.WHO_ICD10, code)}")
    return "\n".join(lines)


def _history(ctx: LetterContext) -> str:
    def quoted(name: str) -> str:
        item = ctx.mri_fields.get(name)
        if not item or not item.value:
            return SURGEON
        return f"{item.value} (MRI report: “{item.evidence_quote}”)"

    return "\n".join(
        [
            f"- Date of injury: {quoted('injury_date')}",
            f"- How the injury happened: {quoted('injury_mechanism')}",
            f"- Imaging: {quoted('study')}, scanned {ctx.fact('scan_date') or SURGEON}",
        ]
    )


def _findings(ctx: LetterContext) -> str:
    if not ctx.findings:
        return f"[MRI report attached; findings not yet extracted: {SURGEON}]"
    lines = ["Quoted verbatim from the attached MRI report:", ""]
    for item in ctx.findings:
        page = f" (page {item.page})" if item.page else ""
        lines.append(f"> {item.evidence_quote}{page}")
    return "\n".join(lines)


def _examination() -> str:
    return "\n".join(f"- {name}: {SURGEON}" for name in EXAM_ITEMS)


def _necessity(ctx: LetterContext) -> str:
    def finding(*words: str) -> Extracted[str] | None:
        return next(
            (f for f in ctx.findings if all(w in f.evidence_quote.casefold() for w in words)),
            None,
        )

    acl = finding("anterior cruciate", "tear")
    meniscus = finding("meniscus", "tear")
    mechanism = (ctx.fact("injury_mechanism") or "").casefold()
    pivoting = any(cue in mechanism for cue in PIVOT_CUES)
    cpts = {item.cpt for item in ctx.case.line_items}
    lines = []
    if "29888" in cpts:
        if acl and meniscus and pivoting and "complete" in acl.evidence_quote.casefold():
            lines.append(
                "- ACL reconstruction (CPT 29888): the MRI findings quoted above show a complete "
                "tear of the anterior cruciate ligament with a concomitant meniscus tear, after a "
                "pivoting sports injury. Commonly used payer criteria accept this combination as "
                "an indication for reconstruction without a prior trial of conservative care "
                "(comparator: Premera Medical Policy 7.01.549, a US payer policy, not Indian "
                "regulation)."
            )
        else:
            lines.append(f"- ACL reconstruction (CPT 29888): indication {SURGEON}")
    if "29881" in cpts:
        if meniscus and "29888" in cpts:
            lines.append(
                "- Meniscectomy (CPT 29881): for the MRI-confirmed meniscus tear, in the same "
                "sitting as the ACL reconstruction."
            )
        else:
            lines.append(f"- Meniscectomy (CPT 29881): indication {SURGEON}")
    lines.append(f"- Treating surgeon's confirmation of medical necessity: {SURGEON}")
    return "\n".join(lines)


def _admission(ctx: LetterContext, role: PolicyRole) -> str:
    case = ctx.case
    hours = role.schedule.claim_filing.pre_admission_intimation_hours
    planned = case.planned_date
    assert planned is not None
    due = planned - timedelta(hours=hours)
    room = case.room_category or SURGEON
    rent = format_inr(case.room_rent_per_day_paise) if case.room_rent_per_day_paise else SURGEON
    stay = f"{case.length_of_stay_days} days" if case.length_of_stay_days else SURGEON
    return "\n".join(
        [
            "- Type of admission: planned",
            f"- Planned date of admission: {_d(planned)}",
            f"- Expected length of stay: {stay}",
            f"- Room category: {room}, room rent {rent} per day",
            f"- Advance intimation: due by {_d(due)} ({hours} hours before admission, an "
            "assumed policy term)",
        ]
    )


def _estimate(ctx: LetterContext) -> str:
    lines = []
    for item in ctx.case.line_items:
        code = f"CPT {item.cpt}, " if item.cpt else ""
        lines.append(
            f"- {item.description} ({code}{item.line_id}): {format_inr(item.amount_paise)}"
        )
    lines.append(f"- Total estimate: {format_inr(ctx.case.total_paise)}")
    return "\n".join(lines)


def _timelines(ctx: LetterContext, role: PolicyRole) -> str:
    if role.step.cashless:
        return "\n".join(
            [
                f"- The cashless decision is due {cite('HI-15b')}.",
                f"- Final discharge authorization is due {cite('HI-16a')}.",
                f"- If it is late, any {cite('HI-16b')}.",
                f"- Insurers and TPAs {cite('HI-17c')}.",
            ]
        )
    return "\n".join(
        [
            f"- {cite('PPI-B-15days')}",
            f"- No claim may be {cite('PPI-B-docs')}.",
        ]
    )


def _assumptions(ctx: LetterContext) -> str:
    lines = []
    for role in ctx.roles:
        filing = role.schedule.claim_filing
        clause = role.schedule.multiple_policies_clause.wording
        hours, days = filing.pre_admission_intimation_hours, filing.reimbursement_filing_days
        lines += [
            f"- {role.insurer}: {role.schedule.assumption_note}",
            f"  - Multiple-policies clause (assumed): {clause}",
            f"  - Filing (assumed): intimate a planned admission {hours} hours before; "
            f"file for reimbursement within {days} days.",
        ]
    lines.append(
        "- Expected amounts are estimates under these assumed terms, from the settlement engine; "
        "they are not a commitment by any insurer."
    )
    return "\n".join(lines)


def _declarations(ctx: LetterContext) -> str:
    return "\n".join(
        [
            f"- Treating surgeon (signature, registration number, date): {SURGEON}",
            "- Patient or insured (signature, date): [to be signed by the patient]",
            "- Attached: MRI report, hospital bill estimate",
            "",
            FICTIONAL,
        ]
    )


def draft_letter(ctx: LetterContext, policy_id: str) -> PreAuthLetter:
    role = ctx.role(policy_id)
    cashless = role.step.cashless
    sections = [
        ("request", "Request", _request(ctx, role, cashless)),
        ("patient_policies", "Patient and policies", _patient_policies(ctx, role)),
        ("other_insurance", "Other insurance and each insurer's role", _other_insurance(ctx, role)),
        ("hospital", "Hospital and treating surgeon", _hospital(ctx, role)),
        ("codes", "Diagnosis and procedure codes", _codes(ctx)),
        ("history", "Injury and history", _history(ctx)),
        ("mri_findings", "MRI findings", _findings(ctx)),
        ("examination", "Clinical examination", _examination()),
        ("necessity", "Medical necessity", _necessity(ctx)),
        ("admission", "Planned admission", _admission(ctx, role)),
        ("estimate", "Itemised cost estimate", _estimate(ctx)),
        ("timelines", "Timelines that apply", _timelines(ctx, role)),
        ("assumptions", "Assumptions", _assumptions(ctx)),
        ("declarations", "Declarations", _declarations(ctx)),
    ]
    return PreAuthLetter(
        policy_id=policy_id,
        claim_id=ctx.case.claim_id,
        sections=[LetterSection(key=k, title=t, body=b) for k, t, b in sections],
    )


def draft_letters(state: AgentState, *, today: date | None = None) -> list[PreAuthLetter]:
    """One letter per insurer for every planned admission, primary insurer first."""
    letters = []
    for case in state.cases:
        if case.setting is CareSetting.INPATIENT and case.planned_date:
            ctx = build_context(state, case.claim_id, today=today)
            letters += [draft_letter(ctx, r.coverage.policy_id) for r in ctx.roles]
    return letters


def letter_text(letter: PreAuthLetter) -> str:
    return "\n\n".join(f"{s.title}\n{s.body}" for s in letter.sections)
