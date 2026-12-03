"""The FHIR R4 subset the mock insurers speak, shaped after the NHCX claim profiles.

Only the elements this project uses are modelled. JSON keys are FHIR's camelCase
(`resourceType`, `preAuthRef`, …); Python attributes are snake_case.

Money: FHIR `Money.value` is a decimal amount of rupees. It is held as `Decimal` and
serialised as a JSON string, so no float ever touches money; `duco.insurers.mapping`
converts it to and from integer paise and rejects fractions of a paisa.
"""

from datetime import date, datetime
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict
from pydantic.alias_generators import to_camel

# Code systems. HL7's own where one exists; the rest are fictional, like every party here.
ADJUDICATION = "http://terminology.hl7.org/CodeSystem/adjudication"
CLAIM_TYPE = "http://terminology.hl7.org/CodeSystem/claim-type"
INFO_CATEGORY = "http://terminology.hl7.org/CodeSystem/claiminformationcategory"
ICD10CM = "http://hl7.org/fhir/sid/icd-10-cm"
WHO_ICD10 = "http://hl7.org/fhir/sid/icd-10"
CPT = "http://www.ama-assn.org/go/cpt"
ISO_4217 = "urn:iso:std:iso:4217"
UCUM = "http://unitsofmeasure.org"
DUCO = "https://duco.example/fhir"
BENEFIT_CATEGORY = f"{DUCO}/CodeSystem/benefit-category"
BENEFIT_TYPE = f"{DUCO}/CodeSystem/benefit-type"
DUCO_ADJUDICATION = f"{DUCO}/CodeSystem/adjudication"
DUCO_INFO = f"{DUCO}/CodeSystem/supporting-info"
ITEM_CATEGORY = f"{DUCO}/CodeSystem/item-category"
QUERY_REASON = f"{DUCO}/CodeSystem/query-reason"
CLAIM_ERROR = f"{DUCO}/CodeSystem/claim-error"
EXT_CASHLESS = f"{DUCO}/StructureDefinition/cashless"
EXT_FILING_DEADLINE = f"{DUCO}/StructureDefinition/filing-deadline"
CLAIM_ID_SYSTEM = f"{DUCO}/claim-id"

Outcome = Literal["queued", "complete", "error", "partial"]
ClaimUse = Literal["claim", "preauthorization", "predetermination"]


class FhirModel(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True, extra="forbid")

    def to_json(self) -> dict:
        """FHIR JSON: camelCase keys, absent elements omitted."""
        return self.model_dump(mode="json", by_alias=True, exclude_none=True)


class Coding(FhirModel):
    system: str | None = None
    code: str
    display: str | None = None


class CodeableConcept(FhirModel):
    coding: list[Coding] = []
    text: str | None = None

    def code(self, system: str | None = None) -> str | None:
        """The first code, or the first code in `system`."""
        return next((c.code for c in self.coding if system is None or c.system == system), None)

    @classmethod
    def of(cls, system: str, code: str, display: str | None = None) -> "CodeableConcept":
        return cls(coding=[Coding(system=system, code=code, display=display)])


class Identifier(FhirModel):
    system: str | None = None
    value: str


class Reference(FhirModel):
    reference: str | None = None
    identifier: Identifier | None = None
    display: str | None = None

    @property
    def id(self) -> str | None:
        """The id part of `Type/id`."""
        return self.reference.rsplit("/", 1)[-1] if self.reference else None


class Money(FhirModel):
    value: Decimal
    currency: Literal["INR"] = "INR"


class Quantity(FhirModel):
    value: Decimal
    unit: str | None = None
    system: str | None = None
    code: str | None = None


class Period(FhirModel):
    start: date | None = None
    end: date | None = None


class Attachment(FhirModel):
    content_type: str | None = None
    title: str | None = None
    url: str | None = None


class Extension(FhirModel):
    url: str
    value_boolean: bool | None = None
    value_date: date | None = None
    value_string: str | None = None


class Meta(FhirModel):
    last_updated: datetime | None = None


class Resource(FhirModel):
    id: str | None = None
    meta: Meta | None = None


# --- Eligibility ---------------------------------------------------------------------


class EligibilityRequestInsurance(FhirModel):
    focal: bool = True
    coverage: Reference


class CoverageEligibilityRequest(Resource):
    resource_type: Literal["CoverageEligibilityRequest"] = "CoverageEligibilityRequest"
    status: Literal["active"] = "active"
    purpose: list[Literal["auth-requirements", "benefits", "discovery", "validation"]]
    patient: Reference
    serviced_date: date | None = None
    created: datetime
    insurer: Reference
    facility: Reference | None = None
    insurance: list[EligibilityRequestInsurance] = []


class Benefit(FhirModel):
    type: CodeableConcept
    allowed_money: Money | None = None
    used_money: Money | None = None


class EligibilityItem(FhirModel):
    category: CodeableConcept
    product_or_service: CodeableConcept | None = None
    description: str | None = None
    network: bool | None = None
    benefit: list[Benefit] = []
    authorization_required: bool | None = None


class EligibilityResponseInsurance(FhirModel):
    coverage: Reference
    inforce: bool
    benefit_period: Period | None = None
    item: list[EligibilityItem] = []


class CoverageEligibilityResponse(Resource):
    resource_type: Literal["CoverageEligibilityResponse"] = "CoverageEligibilityResponse"
    status: Literal["active"] = "active"
    purpose: list[Literal["auth-requirements", "benefits", "discovery", "validation"]]
    patient: Reference
    created: datetime
    request: Reference
    outcome: Outcome
    disposition: str | None = None
    insurer: Reference
    insurance: list[EligibilityResponseInsurance]
    """Required here (optional in FHIR): a response without it is unusable to us."""


# --- Custom operations ($network-status) -------------------------------------------


class Parameter(FhirModel):
    name: str
    value_string: str | None = None
    value_code: str | None = None
    value_boolean: bool | None = None


class Parameters(Resource):
    resource_type: Literal["Parameters"] = "Parameters"
    parameter: list[Parameter]

    def get(self, name: str) -> Parameter | None:
        return next((p for p in self.parameter if p.name == name), None)


# --- Claim and ClaimResponse -----------------------------------------------------------


class ClaimInsurance(FhirModel):
    sequence: int
    focal: bool
    coverage: Reference
    pre_auth_ref: list[str] = []


class ClaimDiagnosis(FhirModel):
    sequence: int
    diagnosis_codeable_concept: CodeableConcept


class SupportingInfo(FhirModel):
    sequence: int
    category: CodeableConcept
    code: CodeableConcept | None = None
    value_string: str | None = None
    value_quantity: Quantity | None = None
    value_attachment: Attachment | None = None


class ClaimItem(FhirModel):
    sequence: int
    category: CodeableConcept | None = None
    product_or_service: CodeableConcept
    diagnosis_sequence: list[int] = []
    serviced_period: Period | None = None
    quantity: Quantity | None = None
    net: Money


class Claim(Resource):
    resource_type: Literal["Claim"] = "Claim"
    identifier: list[Identifier]
    status: Literal["active"] = "active"
    type: CodeableConcept
    use: ClaimUse
    patient: Reference
    billable_period: Period | None = None
    created: datetime
    insurer: Reference
    provider: Reference
    priority: CodeableConcept
    supporting_info: list[SupportingInfo] = []
    diagnosis: list[ClaimDiagnosis] = []
    insurance: list[ClaimInsurance]
    item: list[ClaimItem]
    total: Money


class AdjudicationEntry(FhirModel):
    category: CodeableConcept
    amount: Money | None = None


class ClaimResponseItem(FhirModel):
    item_sequence: int
    adjudication: list[AdjudicationEntry]


class ClaimResponseTotal(FhirModel):
    category: CodeableConcept
    amount: Money


class ProcessNote(FhirModel):
    number: int
    type: Literal["display", "print", "printoper"] = "display"
    text: str


class ClaimResponseError(FhirModel):
    code: CodeableConcept


class CommunicationPayload(FhirModel):
    content_string: str | None = None
    content_attachment: Attachment | None = None


class Communication(Resource):
    resource_type: Literal["Communication"] = "Communication"
    status: Literal["preparation", "in-progress", "completed"] = "completed"
    category: list[CodeableConcept] = []
    subject: Reference | None = None
    about: list[Reference] = []
    in_response_to: list[Reference] = []
    sent: datetime
    sender: Reference
    recipient: list[Reference] = []
    reason_code: list[CodeableConcept] = []
    payload: list[CommunicationPayload] = []


class ClaimResponse(Resource):
    resource_type: Literal["ClaimResponse"] = "ClaimResponse"
    contained: list[Communication] = []
    """An insurer query travels inside the response that raises it, so one call sees it."""
    extension: list[Extension] = []
    identifier: list[Identifier] = []
    status: Literal["active"] = "active"
    type: CodeableConcept
    use: ClaimUse
    patient: Reference
    created: datetime
    insurer: Reference
    request: Reference
    outcome: Outcome
    disposition: str | None = None
    pre_auth_ref: str | None = None
    pre_auth_period: Period | None = None
    item: list[ClaimResponseItem] = []
    total: list[ClaimResponseTotal]
    process_note: list[ProcessNote] = []
    communication_request: list[Reference] = []
    error: list[ClaimResponseError] = []

    def extension_value(self, url: str) -> Extension | None:
        return next((e for e in self.extension if e.url == url), None)


# --- Errors ----------------------------------------------------------------------------


class OperationOutcomeIssue(FhirModel):
    severity: Literal["fatal", "error", "warning", "information"]
    code: str
    """FHIR issue type, e.g. "transient", "throttled", "not-found", "invalid"."""
    diagnostics: str | None = None


class OperationOutcome(Resource):
    resource_type: Literal["OperationOutcome"] = "OperationOutcome"
    issue: list[OperationOutcomeIssue]
