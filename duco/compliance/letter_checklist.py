"""Deterministic IRDAI Part C checklist for pre-auth letters.

Each item is a code check against the letter text and the validated state it was drafted
from. A failed item carries a hint saying what to fix, so the graph can retry the draft or
hand it to a person. Nothing here asks a model.
"""

import re
from collections.abc import Callable

from duco.clinical.codes import lookup, supports
from duco.cob.money import format_inr
from duco.compliance.regulations import cited_ids, forbidden_citations, uncited_quotes
from duco.outputs.letters.draft import FICTIONAL, SURGEON, LetterContext, letter_text
from duco.perception.reconcile import find_page, normalise
from duco.schemas import ChecklistResult, CodeSystem, PreAuthLetter, Severity, ValidationIssue

NODE = "critique_letter"
_EXAM_CLAIM = re.compile(
    r"(lachman|pivot[- ]shift test|anterior drawer)[^.\n]*\b(positive|negative|grade|present)\b",
    re.IGNORECASE,
)
_US_TERMS = re.compile(r"\b(coinsurance|deductible rollover|explanation of benefits)\b", re.I)
_PAGE = re.compile(r"\s*\(page \d+\)$")

HINTS = {
    "both_policies_identified": "name both policies with their policy numbers",
    "other_insurance_roles": "state which insurer is primary and which settles the balance",
    "codes_valid": "use only table codes, with each diagnosis supporting its procedure",
    "injury_documented": "read the injury date and mechanism from the MRI report",
    "mri_findings_verbatim": "quote the MRI findings exactly as the report prints them",
    "exam_not_invented": "leave examination findings to the treating surgeon",
    "necessity_stated": "map the MRI findings to the procedure, then ask the surgeon to confirm",
    "planned_admission": "give the planned date, length of stay and room category",
    "itemised_estimate": "list every estimate line and a total that equals their sum",
    "amounts_match_engine": "copy each insurer's expected amount from the settlement engine",
    "regulations_recorded": "cite regulations only through duco/compliance/regulations.md",
    "assumptions_labelled": "label every assumed policy term as an assumption",
    "indian_terms": "use Indian terms: co-pay, not coinsurance",
    "fictional_notice": "keep the fictional-data notice",
}

Check = Callable[[PreAuthLetter, LetterContext, str, list[str] | None], tuple[bool, str]]


def _section(letter: PreAuthLetter, key: str) -> str:
    return next((s.body for s in letter.sections if s.key == key), "")


def _both_policies(letter, ctx, text, pages):
    body = _section(letter, "patient_policies")
    missing = [r.schedule.policy_number for r in ctx.roles if r.schedule.policy_number not in body]
    return not missing, f"missing policy numbers: {missing}" if missing else "both policies named"


def _roles(letter, ctx, text, pages):
    body = _section(letter, "other_insurance")
    insurers = all(r.insurer in body for r in ctx.roles)
    ok = insurers and "primary" in body and "balance" in body and "HI-18a" in cited_ids(body)
    return ok, "roles and IRDAI ¶18(a) stated" if ok else "insurer roles or ¶18(a) missing"


def _codes(letter, ctx, text, pages):
    body = _section(letter, "codes")
    problems = []
    for item in ctx.case.line_items:
        if not item.cpt or lookup(CodeSystem.CPT, item.cpt) is None:
            problems.append(f"{item.line_id}: CPT {item.cpt} not in the table")
            continue
        for code in item.icd10cm:
            if not supports(code, item.cpt):
                problems.append(f"{item.line_id}: {code} does not support {item.cpt}")
        for code in [item.cpt, *item.icd10cm, *item.who_icd10]:
            if code not in body:
                problems.append(f"{item.line_id}: {code} not printed")
    return not problems, "; ".join(problems) or "codes valid and printed"


def _injury(letter, ctx, text, pages):
    body = _section(letter, "history")
    lines = [line for line in body.splitlines() if "injury" in line.casefold()]
    ok = len(lines) == 2 and not any(SURGEON in line for line in lines)
    return ok, "injury date and mechanism quoted" if ok else "injury date or mechanism missing"


def _findings(letter, ctx, text, pages):
    quotes = [
        _PAGE.sub("", line[2:])
        for line in _section(letter, "mri_findings").splitlines()
        if line.startswith("> ")
    ]
    if not quotes:
        return False, "no MRI findings quoted"
    if pages is not None:
        missing = [q for q in quotes if find_page(q, pages) is None]
    else:
        known = {normalise(f.evidence_quote) for f in ctx.findings}
        missing = [q for q in quotes if normalise(q) not in known]
    if missing:
        return False, f"not in the MRI report: {missing}"
    return True, f"{len(quotes)} findings quoted verbatim"


def _exam(letter, ctx, text, pages):
    body = _section(letter, "examination")
    placeholders = all(line.endswith(SURGEON) for line in body.splitlines() if line.strip())
    outside_quotes = "\n".join(line for line in text.splitlines() if not line.startswith("> "))
    claim = _EXAM_CLAIM.search(outside_quotes)
    ok = bool(body) and placeholders and claim is None
    detail = f"invented exam finding: '{claim.group(0)}'" if claim else "left to the surgeon"
    return ok, detail if ok or claim else "examination section must hold placeholders only"


def _necessity(letter, ctx, text, pages):
    body = _section(letter, "necessity")
    ok = bool(body) and "confirmation of medical necessity" in body
    return ok, "necessity mapped, surgeon to confirm" if ok else "necessity section incomplete"


def _admission(letter, ctx, text, pages):
    body = _section(letter, "admission")
    case = ctx.case
    planned = case.planned_date.strftime("%d/%m/%Y") if case.planned_date else None
    ok = bool(planned and planned in body and "length of stay" in body and "Room category" in body)
    return ok, "date, stay and room given" if ok else "planned admission details missing"


def _estimate(letter, ctx, text, pages):
    body = _section(letter, "estimate")
    case = ctx.case
    amounts = [format_inr(item.amount_paise) for item in case.line_items]
    missing = [a for a in amounts if a not in body]
    summed = sum(item.amount_paise for item in case.line_items)
    if missing:
        return False, f"estimate lines missing: {missing}"
    if summed != case.total_paise or f"Total estimate: {format_inr(case.total_paise)}" not in body:
        return False, f"lines sum to {format_inr(summed)}, total {format_inr(case.total_paise)}"
    return True, f"{len(amounts)} lines, total {format_inr(case.total_paise)}"


def _engine(letter, ctx, text, pages):
    body = _section(letter, "other_insurance")
    expected = [format_inr(r.step.paid_paise) for r in ctx.roles]
    expected.append(format_inr(ctx.adjudication.member_oop_paise))
    missing = [a for a in expected if a not in body]
    return not missing, f"amounts not from the engine: {missing}" if missing else "match engine"


def _regulations(letter, ctx, text, pages):
    bad = uncited_quotes(text) + forbidden_citations(text)
    timeline_ids = cited_ids(_section(letter, "timelines"))
    if bad:
        return False, f"unrecorded or repealed citations: {bad}"
    if not timeline_ids:
        return False, "timelines cite nothing from the registry"
    return True, f"cites {sorted(set(cited_ids(text)))}"


def _assumptions(letter, ctx, text, pages):
    body = _section(letter, "assumptions")
    ok = body.count("(assumed)") >= 2 * len(ctx.roles) and "estimates under these assumed" in body
    return ok, "assumed terms labelled" if ok else "assumed terms not labelled"


def _terms(letter, ctx, text, pages):
    found = _US_TERMS.search(text)
    return found is None, f"US term '{found.group(0)}'" if found else "Indian terms"


def _fictional(letter, ctx, text, pages):
    ok = FICTIONAL in text
    return ok, "notice present" if ok else "fictional-data notice missing"


CHECKS: dict[str, Check] = {
    "both_policies_identified": _both_policies,
    "other_insurance_roles": _roles,
    "codes_valid": _codes,
    "injury_documented": _injury,
    "mri_findings_verbatim": _findings,
    "exam_not_invented": _exam,
    "necessity_stated": _necessity,
    "planned_admission": _admission,
    "itemised_estimate": _estimate,
    "amounts_match_engine": _engine,
    "regulations_recorded": _regulations,
    "assumptions_labelled": _assumptions,
    "indian_terms": _terms,
    "fictional_notice": _fictional,
}


def check_letter(
    letter: PreAuthLetter, ctx: LetterContext, *, mri_pages: list[str] | None = None
) -> list[ChecklistResult]:
    """Run every check. `mri_pages` (the report's text) lets quotes be checked at the source."""
    text = letter_text(letter)
    results = []
    for item, check in CHECKS.items():
        passed, detail = check(letter, ctx, text, mri_pages)
        results.append(ChecklistResult(item=item, passed=passed, detail=detail))
    return results


def issues_for(letter: PreAuthLetter, results: list[ChecklistResult]) -> list[ValidationIssue]:
    return [
        ValidationIssue(
            node=NODE,
            check=r.item,
            message=f"{letter.policy_id}/{letter.claim_id}: {r.detail}",
            severity=Severity.ERROR,
            retryable=True,
            hint=HINTS.get(r.item, ""),
        )
        for r in results
        if not r.passed and r.item in CHECKS
    ]
