"""Deterministic checks on coding. Errors route back to retrieval with a hint; warnings
(specificity the documents don't state) route to human review instead.
"""

from collections.abc import Iterable

from duco.clinical.codes import lookup, normalise, stated_sides, supports
from duco.schemas import (
    ClaimCase,
    CodeChoice,
    CodeSystem,
    CodingDecision,
    Severity,
    ValidationIssue,
)

NODE = "verify_codes"


def _issue(check: str, message: str, hint: str = "", *, warning: bool = False) -> ValidationIssue:
    return ValidationIssue(
        node=NODE,
        check=check,
        message=message,
        hint=hint,
        severity=Severity.WARNING if warning else Severity.ERROR,
        retryable=not warning,
    )


def check_choice(
    choice: CodeChoice,
    *,
    retrieved: set[tuple[CodeSystem, str]],
    evidence: Iterable[str],
    line_ids: set[str],
) -> list[ValidationIssue]:
    """Validate one LLM pick against the tables and the evidence it was shown."""
    label = f"{choice.system} {choice.code}"
    entry = lookup(choice.system, choice.code)
    if entry is None:
        return [_issue("code_exists", f"{label} is not in the local table", "pick a listed code")]
    issues = []
    if not entry.billable:
        issues.append(
            _issue("billable", f"{label} is a category, not a billable code", "use full length")
        )
    if (choice.system, choice.code) not in retrieved:
        issues.append(
            _issue(
                "retrieved",
                f"{label} was not among the retrieved candidates",
                "choose only from the candidates listed for that item",
            )
        )
    if choice.line_id is not None and choice.line_id not in line_ids:
        issues.append(_issue("line_id", f"{label} names unknown line {choice.line_id!r}"))

    evidence = [normalise(text) for text in evidence]
    if not any(normalise(choice.evidence_quote) in text for text in evidence):
        issues.append(
            _issue(
                "evidence_quote",
                f"{label}: evidence quote not found in the documents",
                "quote the supporting text verbatim",
            )
        )
    sides = stated_sides(" ".join(evidence))
    if entry.laterality in ("right", "left") and entry.laterality not in sides:
        issues.append(
            _issue(
                "laterality",
                f"{label} is {entry.laterality}-sided but the documents don't state that side",
                "never infer laterality; use the side the documents state",
            )
        )
    if entry.laterality == "unspecified" and sides:
        issues.append(
            _issue(
                "laterality",
                f"{label} is side-unspecified but the documents state {', '.join(sorted(sides))}",
                "code the stated side",
            )
        )
    if entry.requires_statement and not any(entry.requires_statement in t for t in evidence):
        issues.append(
            _issue(
                "specificity",
                f"{label} needs the documents to state '{entry.requires_statement}'",
                warning=True,
            )
        )
    return issues


def check_choices(
    decision: CodingDecision,
    *,
    retrieved: set[tuple[CodeSystem, str]],
    evidence: Iterable[str],
    line_ids: set[str],
) -> list[ValidationIssue]:
    evidence = list(evidence)
    return [
        issue
        for choice in decision.choices
        for issue in check_choice(choice, retrieved=retrieved, evidence=evidence, line_ids=line_ids)
    ]


def check_case(case: ClaimCase) -> list[ValidationIssue]:
    """Structural checks on a coded claim: every line coded, crosswalk, no duplicates."""
    issues = []
    procedure_groups: dict[str, str] = {}
    for item in case.line_items:
        where = f"{case.claim_id}/{item.line_id}"
        if not item.cpt:
            issues.append(_issue("line_coded", f"{where} has no CPT code"))
            continue
        cpt = lookup(CodeSystem.CPT, item.cpt)
        if cpt is None:
            issues.append(_issue("code_exists", f"{where}: CPT {item.cpt} is not in the table"))
            continue
        seen = procedure_groups.setdefault(cpt.group or item.cpt, item.cpt)
        if seen != item.cpt:
            issues.append(
                _issue(
                    "duplicate_procedure",
                    f"{where}: CPT {item.cpt} and {seen} describe the same procedure",
                )
            )

        entries = [lookup(CodeSystem.ICD10CM, code) for code in item.icd10cm]
        if not item.icd10cm:
            issues.append(_issue("diagnosis", f"{where} has no ICD-10-CM diagnosis"))
            continue
        if any(entry is None for entry in entries):
            missing = [c for c, e in zip(item.icd10cm, entries, strict=True) if e is None]
            issues.append(_issue("code_exists", f"{where}: ICD-10-CM {missing} not in the table"))
            continue
        if entries[0].secondary_only:
            issues.append(
                _issue("secondary_first", f"{where}: {item.icd10cm[0]} cannot be listed first")
            )
        groups = [e.group for e in entries if e.group]
        if len(groups) != len(set(groups)):
            issues.append(
                _issue(
                    "duplicate_diagnosis",
                    f"{where} lists sibling codes for one diagnosis: {item.icd10cm}",
                    "one code per diagnosis",
                )
            )
        if not any(supports(code, item.cpt) for code in item.icd10cm):
            issues.append(
                _issue(
                    "crosswalk",
                    f"{where}: no diagnosis in {item.icd10cm} supports CPT {item.cpt}",
                    "pair the procedure with the diagnosis it treats",
                )
            )
        expected_who = list(dict.fromkeys(e.who_equivalent for e in entries if e.who_equivalent))
        if item.who_icd10 != expected_who:
            issues.append(
                _issue(
                    "who_mapping",
                    f"{where}: WHO codes {item.who_icd10} should be {expected_who}",
                )
            )
    return issues
