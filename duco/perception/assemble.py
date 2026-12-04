"""Turn the verified readings into the claim cases the settlement engine needs.

Plain code, no LLM: every value on a `ClaimCase` is a value a reader extracted (and the
checks in `vision`/`pdf` verified), parsed here into paise, dates and ids. Anything that
can't be parsed or matched becomes an issue instead of a guess:
- an unreadable amount, date or total is an error, so the reading is retried with a hint;
- a patient on no policy, a provider missing from the registry, or documents that disagree
  (an MRI of the other knee, a scan after the planned admission) are warnings for a human.
"""

import re
from dataclasses import dataclass, field
from typing import Any

from duco.clinical.codes import stated_sides
from duco.graph.trace import note
from duco.perception.reconcile import issue, mentions
from duco.perception.vision import parse_dates, parse_paise
from duco.schemas import (
    CareSetting,
    ClaimCase,
    DocumentExtraction,
    DocumentKind,
    LineItem,
    Person,
    PolicySchedule,
    Provider,
    TraceEvent,
    TraceEventType,
    ValidationIssue,
)


@dataclass(frozen=True)
class BillKind:
    prefix: str
    """Used in claim and line ids: CLM-PT-PRIYA, PT-1."""
    setting: CareSetting
    describe: str
    """Turns the bill's diagnosis or procedure into the case description."""
    subject: str
    """The field the description is built from."""


BILLS = {
    DocumentKind.PT_INVOICE: BillKind(
        "PT", CareSetting.OPD, "Outpatient physiotherapy: {}", "diagnosis"
    ),
    DocumentKind.SURGEON_ESTIMATE: BillKind(
        "SURG", CareSetting.INPATIENT, "Planned inpatient procedure: {}", "procedure"
    ),
}
_TITLES = {"mr", "mrs", "ms", "miss", "dr", "master", "baby"}
_STAY = re.compile(r"(\d+)\s*(?:days?|nights?)\b", re.IGNORECASE)


@dataclass
class Assembly:
    people: list[Person] = field(default_factory=list)
    cases: list[ClaimCase] = field(default_factory=list)
    issues: list[ValidationIssue] = field(default_factory=list)
    trace: list[TraceEvent] = field(default_factory=list)


def name_words(name: str) -> list[str]:
    words = re.sub(r"[^\w\s]", " ", name).casefold().split()
    return [w for w in words if w not in _TITLES]


def person_id(name: str) -> str:
    """ "AARAV SEN", "Mr. Aarav Sen" → "aarav-sen", the id the policy schedules use."""
    return "-".join(name_words(name))


def display_name(name: str) -> str:
    words = name_words(name)
    return " ".join(w.capitalize() for w in words)


def _value(extraction: DocumentExtraction, name: str) -> str | None:
    found = extraction.fields.get(name)
    return found.value if found and found.value else None


class _Assembler:
    def __init__(
        self,
        extractions: dict[str, DocumentExtraction],
        schedules: dict[str, PolicySchedule],
        providers: list[Provider],
    ) -> None:
        self.extractions = extractions
        self.members = {m.person_id for s in schedules.values() for m in s.members}
        self.providers = providers
        self.out = Assembly()
        self.people: dict[str, Person] = {}

    def run(self) -> Assembly:
        for doc_id, extraction in sorted(self.extractions.items()):
            if extraction.kind in BILLS:
                case = self.bill(doc_id, extraction, BILLS[extraction.kind])
                if case is not None:
                    self.out.cases.append(case)
        mri = [e for e in self.extractions.values() if e.kind is DocumentKind.MRI_REPORT]
        for extraction in mri:
            self.link_mri(extraction)
        self.out.people = sorted(self.people.values(), key=lambda p: p.person_id)
        self.out.trace.append(
            note(
                TraceEventType.DECISION,
                f"assembled {len(self.out.cases)} claim(s) from the readings",
                claims={c.claim_id: c.source_doc_ids for c in self.out.cases},
                providers={c.claim_id: c.provider.provider_id for c in self.out.cases},
                issues=[i.message for i in self.out.issues],
            )
        )
        return self.out

    def patient(self, doc_id: str, extraction: DocumentExtraction) -> str | None:
        name = _value(extraction, "patient_name")
        if name is None:
            self.error(doc_id, "patient_name", "no patient name", "read the patient's name")
            return None
        pid = person_id(name)
        if pid not in self.members:
            self.warn(doc_id, "patient_not_insured", f"patient {name!r} is on no policy")
        self.people.setdefault(pid, Person(person_id=pid, full_name=display_name(name)))
        return pid

    def provider(self, doc_id: str, extraction: DocumentExtraction) -> Provider | None:
        name = _value(extraction, "provider_name")
        if name is None:
            self.error(
                doc_id,
                "provider_name",
                "no provider name",
                "read the hospital or clinic name from the letterhead",
            )
            return None
        matches = [p for p in self.providers if mentions(name, p.name)]
        if len(matches) != 1:
            self.warn(
                doc_id,
                "provider_unknown",
                f"provider {name!r} matches {len(matches)} registry entries",
            )
            return None
        return matches[0]

    def bill(self, doc_id: str, extraction: DocumentExtraction, kind: BillKind) -> ClaimCase | None:
        patient = self.patient(doc_id, extraction)
        provider = self.provider(doc_id, extraction)
        items = self.line_items(doc_id, extraction, kind.prefix)
        stated = extraction.stated_total_paise
        total = stated.value if stated else None
        if total is None:
            self.error(doc_id, "stated_total", "no stated total", "read the bill's total")
        if patient is None or provider is None or items is None or total is None:
            return None

        subject = _value(extraction, kind.subject)
        description = (
            kind.describe.format(subject) if subject else "; ".join(i.description for i in items)
        )
        dates: dict[str, Any] = {}
        if kind.setting is CareSetting.OPD:
            service = sorted({d for item in items for d in item.dates_of_service})
            if not service:
                service = sorted(set(parse_dates(_value(extraction, "session_log"))))
            if not service:
                self.error(doc_id, "service_dates", "no date of service", "read the session dates")
                return None
            dates["service_dates"] = service
        else:
            planned = parse_dates(_value(extraction, "planned_date"))
            if not planned:
                self.error(
                    doc_id, "planned_date", "no readable planned date", "read the admission date"
                )
                return None
            dates["planned_date"] = planned[0]
            # Both feed the proportionate room-rent deduction: printed but unparsed is an error.
            stay_text = _value(extraction, "length_of_stay")
            stay = _STAY.search(stay_text or "")
            rent_text = _value(extraction, "room_rent_per_day")
            rent = parse_paise(rent_text)
            if stay_text and not stay:
                self.error(
                    doc_id,
                    "length_of_stay",
                    f"stay {stay_text!r} has no day count",
                    "read the number of days of the stay",
                )
                return None
            if rent_text and rent is None:
                self.error(
                    doc_id,
                    "room_rent",
                    f"room rent {rent_text!r} is not an amount",
                    "read the room rent per day as printed",
                )
                return None
            dates["length_of_stay_days"] = int(stay.group(1)) if stay else None
            dates["room_category"] = _value(extraction, "room_category")
            dates["room_rent_per_day_paise"] = rent

        return ClaimCase(
            claim_id=self.claim_id(kind.prefix, patient),
            patient_id=patient,
            setting=kind.setting,
            description=description,
            line_items=items,
            total_paise=total,
            provider=provider,
            source_doc_ids=[doc_id],
            **dates,
        )

    def line_items(
        self, doc_id: str, extraction: DocumentExtraction, prefix: str
    ) -> list[LineItem] | None:
        if not extraction.line_items:
            self.error(doc_id, "line_items", "no line items", "read every priced line")
            return None
        items = []
        for n, item in enumerate(extraction.line_items, start=1):
            if item.amount_paise.value is None or not item.description.value:
                self.error(
                    doc_id,
                    "line_item",
                    f"line {n} has no amount or description",
                    f"read line {n}'s description and amount",
                )
                return None
            units = item.units.value if item.units and item.units.value else 1
            served = item.dates_of_service.value if item.dates_of_service else None
            items.append(
                LineItem(
                    line_id=f"{prefix}-{n}",
                    description=item.description.value,
                    units=units,
                    amount_paise=item.amount_paise.value,
                    dates_of_service=sorted(served or []),
                )
            )
        return items

    def claim_id(self, prefix: str, patient: str) -> str:
        base = f"CLM-{prefix}-{patient.split('-')[0].upper()}"
        taken = {c.claim_id for c in self.out.cases}
        n, claim_id = 1, base
        while claim_id in taken:
            n += 1
            claim_id = f"{base}-{n}"
        return claim_id

    def link_mri(self, extraction: DocumentExtraction) -> None:
        """Attach the MRI to the same patient's inpatient claim and check the two agree."""
        doc_id = extraction.doc_id
        name = _value(extraction, "patient_name")
        pid = person_id(name) if name else None
        cases = [
            c for c in self.out.cases if c.patient_id == pid and c.setting is CareSetting.INPATIENT
        ]
        if not cases:
            self.warn(doc_id, "mri_unmatched", f"MRI patient {name!r} has no planned admission")
            return
        case = cases[0]
        case.source_doc_ids.append(doc_id)

        scanned = " ".join(filter(None, (_value(extraction, f) for f in ("laterality", "study"))))
        planned_text = " ".join([case.description, *(i.description for i in case.line_items)])
        mri_sides, planned_sides = stated_sides(scanned), stated_sides(planned_text)
        if mri_sides and planned_sides and not mri_sides & planned_sides:
            self.warn(
                doc_id,
                "laterality_conflict",
                f"MRI is of the {'/'.join(sorted(mri_sides))} side but {case.claim_id} "
                f"plans the {'/'.join(sorted(planned_sides))} side",
            )
        scan = parse_dates(_value(extraction, "scan_date"))
        if scan and case.planned_date and scan[0] > case.planned_date:
            self.warn(
                doc_id,
                "scan_after_admission",
                f"MRI dated {scan[0]} is after {case.claim_id}'s planned admission "
                f"{case.planned_date}",
            )

    def error(self, doc_id: str, check: str, message: str, hint: str) -> None:
        self.out.issues.append(issue(check, f"{doc_id}: {message}", hint))

    def warn(self, doc_id: str, check: str, message: str) -> None:
        self.out.issues.append(issue(check, f"{doc_id}: {message}", warning=True))


def assemble(
    extractions: dict[str, DocumentExtraction],
    schedules: dict[str, PolicySchedule],
    providers: list[Provider],
) -> Assembly:
    """Claim cases and patients from the readings; see the module docstring."""
    return _Assembler(extractions, schedules, providers).run()
