"""Conversions between our contracts (`duco.schemas`) and the FHIR wire resources.

The client uses `claim_from_case` to build what it sends; the mock insurer uses
`case_from_claim` to read it back. A round trip keeps everything settlement needs.
"""

from datetime import datetime
from decimal import Decimal

from duco.insurers import fhir
from duco.schemas import CareSetting, ClaimCase, LineItem, Provider

PAISE_PER_RUPEE = 100

# Supporting-info categories carried on a Claim (codes in fhir.DUCO_INFO).
INFO_DESCRIPTION = "description"
INFO_LENGTH_OF_STAY = "length-of-stay"
INFO_ROOM_CATEGORY = "room-category"
INFO_ROOM_RENT = "room-rent-per-day"
INFO_PRIOR_PAYER_PAID = "prior-payer-paid"
INFO_ATTACHMENT = "attachment"
ITEM_NON_PAYABLE = "non-payable"


def money(paise: int) -> fhir.Money:
    return fhir.Money(value=(Decimal(paise) / PAISE_PER_RUPEE).quantize(Decimal("0.01")))


def to_paise(value: fhir.Money | fhir.Quantity) -> int:
    """Rupees on the wire back to integer paise; a fraction of a paisa is an error."""
    paise = value.value * PAISE_PER_RUPEE
    if paise != paise.to_integral_value():
        raise ValueError(f"{value.value} INR is not a whole number of paise")
    return int(paise)


def inr_quantity(paise: int) -> fhir.Quantity:
    return fhir.Quantity(value=money(paise).value, unit="INR", system=fhir.ISO_4217, code="INR")


def patient_ref(person_id: str) -> fhir.Reference:
    return fhir.Reference(reference=f"Patient/{person_id}")


def coverage_ref(policy_id: str) -> fhir.Reference:
    return fhir.Reference(reference=f"Coverage/{policy_id}")


def ref_id(reference: fhir.Reference, kind: str) -> str:
    if not reference.reference or not reference.reference.startswith(f"{kind}/"):
        raise ValueError(f"expected a {kind} reference, got {reference.reference!r}")
    return reference.reference.removeprefix(f"{kind}/")


def _info(seq: int, code: str, **value) -> fhir.SupportingInfo:
    category = fhir.CodeableConcept.of(fhir.DUCO_INFO, code)
    return fhir.SupportingInfo(sequence=seq, category=category, **value)


def claim_from_case(
    case: ClaimCase,
    *,
    policy_id: str,
    payer_sequence: list[str],
    use: fhir.ClaimUse,
    created: datetime,
    insurer_display: str | None = None,
    prior_payer_paid_paise: int | None = None,
    attachments: list[str] | None = None,
) -> fhir.Claim:
    """The FHIR Claim for `case`, addressed to `policy_id` as one of `payer_sequence`."""
    infos: list[fhir.SupportingInfo] = []

    def add(code: str, **value) -> None:
        infos.append(_info(len(infos) + 1, code, **value))

    add(INFO_DESCRIPTION, value_string=case.description)
    if case.length_of_stay_days is not None:
        add(
            INFO_LENGTH_OF_STAY,
            value_quantity=fhir.Quantity(
                value=Decimal(case.length_of_stay_days), unit="d", system=fhir.UCUM, code="d"
            ),
        )
    if case.room_category:
        add(INFO_ROOM_CATEGORY, value_string=case.room_category)
    if case.room_rent_per_day_paise is not None:
        add(INFO_ROOM_RENT, value_quantity=inr_quantity(case.room_rent_per_day_paise))
    if prior_payer_paid_paise is not None:
        add(INFO_PRIOR_PAYER_PAID, value_quantity=inr_quantity(prior_payer_paid_paise))
    for doc_id in attachments or []:
        add(INFO_ATTACHMENT, value_attachment=fhir.Attachment(title=doc_id))

    diagnoses: list[fhir.ClaimDiagnosis] = []
    diagnosis_seq: dict[tuple[str, str], int] = {}

    def diagnosis(system: str, code: str) -> int:
        if (system, code) not in diagnosis_seq:
            diagnosis_seq[system, code] = len(diagnoses) + 1
            diagnoses.append(
                fhir.ClaimDiagnosis(
                    sequence=diagnosis_seq[system, code],
                    diagnosis_codeable_concept=fhir.CodeableConcept.of(system, code),
                )
            )
        return diagnosis_seq[system, code]

    items = []
    for n, line in enumerate(case.line_items, start=1):
        seqs = [diagnosis(fhir.ICD10CM, c) for c in line.icd10cm]
        seqs += [diagnosis(fhir.WHO_ICD10, c) for c in line.who_icd10]
        dates = line.dates_of_service
        items.append(
            fhir.ClaimItem(
                sequence=n,
                category=(
                    fhir.CodeableConcept.of(fhir.ITEM_CATEGORY, ITEM_NON_PAYABLE)
                    if line.non_payable
                    else None
                ),
                product_or_service=fhir.CodeableConcept(
                    coding=[fhir.Coding(system=fhir.CPT, code=line.cpt)] if line.cpt else [],
                    text=f"{line.line_id}: {line.description}",
                ),
                diagnosis_sequence=seqs,
                serviced_period=fhir.Period(start=min(dates), end=max(dates)) if dates else None,
                quantity=fhir.Quantity(value=Decimal(line.units)),
                net=money(line.amount_paise),
            )
        )

    dates = [d for line in case.line_items for d in line.dates_of_service] + case.service_dates
    if case.planned_date:
        dates.append(case.planned_date)
    inpatient = case.setting == CareSetting.INPATIENT
    return fhir.Claim(
        identifier=[fhir.Identifier(system=fhir.CLAIM_ID_SYSTEM, value=case.claim_id)],
        type=fhir.CodeableConcept.of(
            fhir.CLAIM_TYPE, "institutional" if inpatient else "professional"
        ),
        use=use,
        patient=patient_ref(case.patient_id),
        billable_period=fhir.Period(start=min(dates), end=max(dates)) if dates else None,
        created=created,
        insurer=fhir.Reference(reference=f"Organization/{policy_id}", display=insurer_display),
        provider=fhir.Reference(
            reference=f"Organization/{case.provider.provider_id}", display=case.provider.name
        ),
        priority=fhir.CodeableConcept.of(
            "http://terminology.hl7.org/CodeSystem/processpriority", "normal"
        ),
        supporting_info=infos,
        diagnosis=diagnoses,
        insurance=[
            fhir.ClaimInsurance(sequence=n, focal=pid == policy_id, coverage=coverage_ref(pid))
            for n, pid in enumerate(payer_sequence, start=1)
        ],
        item=items,
        total=money(case.total_paise),
    )


def _find_info(claim: fhir.Claim, code: str) -> list[fhir.SupportingInfo]:
    return [i for i in claim.supporting_info if i.category.code(fhir.DUCO_INFO) == code]


def prior_payer_paid_paise(claim: fhir.Claim) -> int | None:
    found = _find_info(claim, INFO_PRIOR_PAYER_PAID)
    return to_paise(found[0].value_quantity) if found and found[0].value_quantity else None


def attachment_titles(claim: fhir.Claim) -> list[str]:
    return [
        i.value_attachment.title
        for i in _find_info(claim, INFO_ATTACHMENT)
        if i.value_attachment and i.value_attachment.title
    ]


def case_from_claim(claim: fhir.Claim) -> ClaimCase:
    """Rebuild the ClaimCase an insurer adjudicates. Network status is left to the insurer."""
    by_seq = {d.sequence: d.diagnosis_codeable_concept for d in claim.diagnosis}
    lines = []
    for item in claim.item:
        text = item.product_or_service.text or f"L{item.sequence}: item {item.sequence}"
        line_id, _, description = text.partition(": ")
        diagnoses = [by_seq[s] for s in item.diagnosis_sequence if s in by_seq]
        period = item.serviced_period
        dates = []
        if period and period.start:
            dates = sorted({period.start, period.end or period.start})
        lines.append(
            LineItem(
                line_id=line_id,
                description=description or line_id,
                cpt=item.product_or_service.code(fhir.CPT),
                icd10cm=[c for d in diagnoses if (c := d.code(fhir.ICD10CM))],
                who_icd10=[c for d in diagnoses if (c := d.code(fhir.WHO_ICD10))],
                units=int(item.quantity.value) if item.quantity else 1,
                amount_paise=to_paise(item.net),
                dates_of_service=dates,
                non_payable=bool(
                    item.category and item.category.code(fhir.ITEM_CATEGORY) == ITEM_NON_PAYABLE
                ),
            )
        )

    inpatient = claim.type.code(fhir.CLAIM_TYPE) == "institutional"
    description = _find_info(claim, INFO_DESCRIPTION)
    stay = _find_info(claim, INFO_LENGTH_OF_STAY)
    room_category = _find_info(claim, INFO_ROOM_CATEGORY)
    room_rent = _find_info(claim, INFO_ROOM_RENT)
    period = claim.billable_period
    service_dates = sorted({d for line in lines for d in line.dates_of_service})
    return ClaimCase(
        claim_id=claim.identifier[0].value,
        patient_id=ref_id(claim.patient, "Patient"),
        setting=CareSetting.INPATIENT if inpatient else CareSetting.OPD,
        description=(description[0].value_string or "") if description else "",
        planned_date=period.start if inpatient and claim.use != "claim" and period else None,
        service_dates=[] if inpatient and claim.use != "claim" else service_dates,
        length_of_stay_days=int(stay[0].value_quantity.value)
        if stay and stay[0].value_quantity
        else None,
        room_category=room_category[0].value_string if room_category else None,
        room_rent_per_day_paise=to_paise(room_rent[0].value_quantity)
        if room_rent and room_rent[0].value_quantity
        else None,
        line_items=lines,
        total_paise=to_paise(claim.total),
        provider=Provider(
            provider_id=ref_id(claim.provider, "Organization"),
            name=claim.provider.display or "",
            city="",
        ),
    )
