import json
from datetime import date
from decimal import Decimal

import pytest
from pydantic import ValidationError

from duco.schemas import (
    Accumulators,
    AgentState,
    ApprovalDecision,
    ClaimCase,
    CodeAssignment,
    CodingDecision,
    DocumentExtraction,
    DocumentReading,
    Extracted,
    InsurerSubmission,
    LetterReview,
    LineItem,
    PolicySchedule,
    Position,
    Provider,
    ReviewAction,
    ReviewAnswer,
    SubmissionStatus,
    TaskPlan,
)


def _case(**overrides):
    fields = {
        "claim_id": "C1",
        "patient_id": "priya-sen",
        "setting": "opd",
        "description": "physiotherapy",
        "service_dates": [date(2026, 11, 20), date(2026, 10, 5)],
        "line_items": [{"line_id": "L1", "description": "session", "amount_paise": 100}],
        "total_paise": 100,
        "provider": {"provider_id": "P1", "name": "Clinic", "city": "Mumbai"},
    }
    return ClaimCase.model_validate(fields | overrides)


@pytest.mark.parametrize("amount", [1.0, 100.5, "100", -1])
def test_paise_rejects_floats_strings_and_negatives(amount):
    with pytest.raises(ValidationError):
        LineItem(line_id="L1", description="x", amount_paise=amount)


def test_paise_round_trips_through_json():
    item = LineItem(line_id="L1", description="x", amount_paise=45_000_000)
    assert LineItem.model_validate_json(item.model_dump_json()) == item


def test_unknown_fields_are_rejected():
    with pytest.raises(ValidationError):
        Provider(provider_id="P1", name="x", city="Mumbai", netwrok_status={})


def test_claim_needs_a_date():
    with pytest.raises(ValidationError, match="planned_date"):
        _case(service_dates=[])


def test_claims_are_processed_from_their_first_service_date():
    assert _case().processing_date == date(2026, 10, 5)
    planned = _case(service_dates=[], planned_date=date(2026, 12, 15), setting="inpatient")
    assert planned.processing_date == date(2026, 12, 15)


def test_line_item_total_is_derived_not_trusted():
    case = _case(total_paise=999)
    assert case.line_items_total_paise == 100
    assert case.total_paise == 999


def test_percent_must_be_between_0_and_100():
    with pytest.raises(ValidationError, match="percentage"):
        PolicySchedule.model_validate({"copay_percent": Decimal("120")})


def test_usage_key_scopes_benefits_by_person_or_family():
    assert Accumulators.usage_key("opd_physiotherapy", "priya-sen") == "opd_physiotherapy:priya-sen"
    assert Accumulators.usage_key("opd_physiotherapy", None) == "opd_physiotherapy:family"


def test_extracted_is_generic_over_its_value():
    field = Extracted[int](value=3_000_000, evidence_quote="₹30,000", source="pt_invoice")
    assert field.value == 3_000_000
    with pytest.raises(ValidationError):
        Extracted[int](value="thirty", evidence_quote="x", source="pt_invoice")


@pytest.mark.parametrize(
    "model",
    [DocumentExtraction, DocumentReading, CodeAssignment, CodingDecision, TaskPlan, LetterReview],
)
def test_llm_filled_schemas_have_no_numeric_bounds(model):
    # Bounds live in after-validators, so the schema works in any strict structured-output mode.
    schema = json.dumps(model.model_json_schema())
    for keyword in ("minimum", "maximum", "exclusiveMinimum", "oneOf"):
        assert f'"{keyword}"' not in schema


def test_agent_state_starts_empty():
    state = AgentState(run_id="r1")
    assert state.cases == [] and state.trace == [] and state.retries == {}


@pytest.mark.parametrize("model", [DocumentReading, TaskPlan, LetterReview])
def test_reading_schemas_have_no_free_form_objects(model):
    # Structured outputs drop additionalProperties, so a dict field would reach the model empty.
    def walk(node):
        if isinstance(node, dict):
            assert not isinstance(node.get("additionalProperties"), dict)
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(model.model_json_schema())


def test_a_submission_starts_planned_and_records_the_engine_amount():
    sub = InsurerSubmission(
        claim_id="CLM-SURG-AARAV",
        policy_id="PLAN-A",
        use="preauthorization",
        position=Position.FIRST,
        payer_sequence=["PLAN-A", "PLAN-B"],
        expected_paid_paise=40050000,
    )
    assert sub.status is SubmissionStatus.PLANNED and sub.insurer_paid_paise is None
    with pytest.raises(ValidationError):
        sub.model_validate({**sub.model_dump(), "use": "predetermination"})
    with pytest.raises(ValidationError):
        sub.model_validate({**sub.model_dump(), "expected_paid_paise": -1})


def test_an_approval_must_say_yes_or_no():
    assert ApprovalDecision.model_validate({"approved": True}).approver == ""
    with pytest.raises(ValidationError):
        ApprovalDecision.model_validate({"approve": "yes"})


def test_a_review_answer_names_its_action_and_keeps_typed_corrections():
    answer = ReviewAnswer.model_validate(
        {"action": "continue", "corrections": {"pt_invoice": {"stated_total_paise": 3000000}}}
    )
    assert answer.action is ReviewAction.CONTINUE
    assert answer.corrections["pt_invoice"]["stated_total_paise"] == 3000000
    assert ReviewAnswer.model_validate({"action": "stop"}).corrections == {}
    with pytest.raises(ValidationError):
        ReviewAnswer.model_validate({"action": "approve"})
    with pytest.raises(ValidationError):
        ReviewAnswer.model_validate({"approved": True})
