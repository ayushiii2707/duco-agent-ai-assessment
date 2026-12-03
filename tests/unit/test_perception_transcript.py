"""Transcript reading against the real mock transcript, with fake model replies."""

from duco.config import REPO_ROOT
from duco.perception import transcript
from duco.schemas import (
    DocumentKind,
    DocumentReading,
    Intent,
    Modality,
    QuotedField,
    Severity,
    SourceDocument,
    TaskPlan,
)

DOC = SourceDocument(
    doc_id="voice_transcript",
    kind=DocumentKind.VOICE_TRANSCRIPT,
    modality=Modality.TEXT,
    path="inputs/voice_transcript.txt",
)
FULL_PLAN = TaskPlan(
    intents=list(Intent),
    people=["Priya Sen", "Aarav Sen"],
    claims_mentioned=["Priya's physiotherapy", "Aarav's knee surgery"],
    briefing_languages=["en", "hi"],
)
FACTS = DocumentReading(
    fields=[
        QuotedField(
            name="injury_date",
            value="8 November",
            evidence_quote="I twisted my right knee playing football on the 8th of November.",
        ),
        QuotedField(
            name="planned_admission",
            value="15th of December",
            evidence_quote="the admission is planned for the 15th of December",
        ),
    ]
)


def _fake(plan=FULL_PLAN, facts=FACTS):
    def structured(*, system, content, schema):
        assert "<transcript>" in content[0]["text"]
        return plan if schema is TaskPlan else facts

    return structured


def _checks(result):
    return {(i.check, i.severity) for i in result.issues}


def test_complete_plan_and_quoted_facts_pass():
    result = transcript.read_transcript(DOC, structured=_fake())
    assert result.issues == []
    assert result.task_plan == FULL_PLAN
    assert (
        result.extraction.fields["injury_date"].confidence == 0.6
    )  # quote verified; value paraphrased
    assert result.extraction.passes_agree


def test_a_requested_output_missing_from_the_plan_is_an_error():
    plan = FULL_PLAN.model_copy(
        update={"intents": [i for i in Intent if i is not Intent.AUDIO_BRIEFING]}
    )
    result = transcript.read_transcript(DOC, structured=_fake(plan=plan))
    assert _checks(result) == {("intent_missing", Severity.ERROR)}


def test_a_requested_language_missing_from_the_plan_is_an_error():
    plan = FULL_PLAN.model_copy(update={"briefing_languages": ["en"]})
    result = transcript.read_transcript(DOC, structured=_fake(plan=plan))
    assert _checks(result) == {("language_missing", Severity.ERROR)}


def test_an_intent_nobody_asked_for_goes_to_review(tmp_path):
    text = (REPO_ROOT / DOC.path).read_text().replace("picture", "breakdown")
    (tmp_path / "inputs").mkdir()
    (tmp_path / DOC.path).write_text(text)
    result = transcript.read_transcript(DOC, root=tmp_path, structured=_fake())
    assert _checks(result) == {("intent_unsupported", Severity.WARNING)}


def test_an_invented_fact_quote_is_an_error():
    facts = DocumentReading(
        fields=[
            QuotedField(name="mri_date", value="10 Nov", evidence_quote="the MRI was on the 10th")
        ]
    )
    result = transcript.read_transcript(DOC, structured=_fake(facts=facts))
    assert _checks(result) == {("evidence_quote", Severity.ERROR)}
    assert result.extraction.fields["mri_date"].confidence == 0.0


def test_one_reading_of_a_fact_is_verified_but_never_corroborated():
    facts = DocumentReading(
        fields=[
            QuotedField(
                name="planned_admission",
                value="the 15th of December",
                evidence_quote="the admission is planned for the 15th of December",
            )
        ]
    )
    result = transcript.read_transcript(DOC, structured=_fake(facts=facts))
    assert result.extraction.fields["planned_admission"].confidence == 0.6


def test_a_bare_how_much_is_not_a_request_for_out_of_pocket(tmp_path):
    text = (REPO_ROOT / DOC.path).read_text()
    text = text.replace("total kitna lagega", "kya hoga").replace(
        "exactly how much we will pay from our own pocket, in rupees", "the claim status"
    )
    (tmp_path / "inputs").mkdir()
    (tmp_path / DOC.path).write_text(text)
    plan = FULL_PLAN.model_copy(
        update={"intents": [i for i in Intent if i is not Intent.OUT_OF_POCKET]}
    )
    result = transcript.read_transcript(DOC, root=tmp_path, structured=_fake(plan=plan))
    assert "how much" in text  # still said, about upfront cash
    assert _checks(result) == set()


def test_passes_agree_reflects_the_plan_check_not_fact_quotes():
    facts = DocumentReading(
        fields=[QuotedField(name="mri_date", value="10 Nov", evidence_quote="not in transcript")]
    )
    result = transcript.read_transcript(DOC, structured=_fake(facts=facts))
    assert result.extraction.passes_agree
    assert _checks(result) == {("evidence_quote", Severity.ERROR)}
