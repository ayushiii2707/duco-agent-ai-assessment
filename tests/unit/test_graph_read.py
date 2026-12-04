"""The real reading nodes: documents found, plan from the voice note, targeted re-reads."""

from duco import llm
from duco.config import get_settings
from duco.graph import replay
from duco.graph.build import run_case
from duco.graph.nodes import read
from duco.graph.trace import read_trace
from duco.perception.reconcile import issue
from duco.perception.vision import ReadResult
from duco.schemas import (
    AgentState,
    DocumentKind,
    Intent,
    Modality,
    TaskPlan,
    TraceEventType,
)


def _path(trace_path):
    return [e.node for e in read_trace(trace_path) if e.event is TraceEventType.NODE_ENTER]


def test_the_four_inputs_are_found_with_their_kind_and_fingerprint():
    docs = {d.doc_id: d for d in read.discover_documents(get_settings().inputs_dir)}
    assert set(docs) == {k.value for k in DocumentKind}
    assert docs["mri_report"].modality is Modality.PDF and docs["mri_report"].page_count == 2
    assert docs["surgeon_estimate"].modality is Modality.IMAGE
    assert docs["pt_invoice"].path == "inputs/pt_invoice.png"
    assert all(len(d.sha256) == 64 for d in docs.values())


def test_the_plan_comes_from_the_voice_note():
    update = read.intake_router(
        AgentState(run_id="r"), readers=replay.readers(), inputs_dir=get_settings().inputs_dir
    )
    assert set(update["task_plan"].intents) == set(Intent)
    assert "voice_transcript" in update["extractions"]


def test_a_given_plan_wins_and_the_voice_note_is_still_read():
    given = TaskPlan(intents=[Intent.OUT_OF_POCKET])
    update = read.intake_router(
        AgentState(run_id="r", task_plan=given),
        readers=replay.readers(),
        inputs_dir=get_settings().inputs_dir,
    )
    assert update["task_plan"] == given
    assert "voice_transcript" in update["extractions"]


def test_an_unreadable_voice_note_falls_back_to_every_output_and_says_so():
    def down(doc, **_):
        raise llm.LLMUnavailable("api down", 503)

    update = read.intake_router(
        AgentState(run_id="r"),
        readers=replay.readers(transcript=down),
        inputs_dir=get_settings().inputs_dir,
    )
    assert set(update["task_plan"].intents) == set(Intent)
    events = [(e.event, e.reason) for e in update["trace"]]
    assert (TraceEventType.ERROR, "voice note unreadable") in events


class FlakyInvoice:
    """Misreads the invoice total once, then reads it right when given the check's hint."""

    def __init__(self):
        self.calls = []

    def __call__(self, doc, *, hints=(), **_):
        self.calls.append((doc.doc_id, list(hints)))
        result = replay.replay_image(doc)
        if doc.doc_id == "pt_invoice" and not hints:
            result.issues.append(
                issue(
                    "arithmetic",
                    "pt_invoice: line items 30,000 != total 3,000",
                    "re-read the stated total",
                )
            )
        return result


def test_a_failed_check_re_reads_only_that_document_with_its_hint(tmp_path):
    flaky = FlakyInvoice()
    state, trace_path = run_case(
        runs_dir=tmp_path, png=False, services=replay.services(image=flaky)
    )
    assert _path(trace_path)[:6] == [
        "intake_router",
        "extract",
        "verify_extraction",
        "extract",
        "verify_extraction",
        "clinical_code",
    ]
    assert flaky.calls == [
        ("pt_invoice", []),
        ("surgeon_estimate", []),
        ("pt_invoice", ["re-read the stated total"]),
    ]
    assert state.retries["extract"] == 1
    assert len(state.cases) == 2 and state.recommendation is not None


def test_an_unreachable_reader_goes_to_a_human(tmp_path):
    def offline(doc, **_):
        raise llm.LLMCacheMiss("no cached response (offline mode)")

    state, trace_path = run_case(
        runs_dir=tmp_path, png=False, services=replay.services(pdf=offline)
    )
    path = _path(trace_path)
    assert path[:4] == ["intake_router", "extract", "verify_extraction", "human_review"]
    checks = {i.check for i in state.validation_errors}
    assert "reader_unavailable" in checks
    assert state.strategies == []


def test_a_disagreeing_reading_goes_to_a_human_without_a_retry(tmp_path):
    def unsure(doc, **_):
        result = replay.replay_image(doc)
        if doc.doc_id == "surgeon_estimate":
            result.issues.append(
                issue("passes_disagree", "surgeon_estimate: 13/12 vs 15/12", warning=True)
            )
        return ReadResult(result.extraction, result.issues, result.trace)

    _, trace_path = run_case(runs_dir=tmp_path, png=False, services=replay.services(image=unsure))
    assert _path(trace_path)[:4] == [
        "intake_router",
        "extract",
        "verify_extraction",
        "human_review",
    ]
    assert _path(trace_path).count("extract") == 1


def test_claims_come_from_the_readings_not_a_fixture(tmp_path):
    state, _ = run_case(runs_dir=tmp_path, png=False)
    by_id = {c.claim_id: c for c in state.cases}
    assert "ACL RECONSTRUCTION" in by_id["CLM-SURG-AARAV"].description
    assert by_id["CLM-SURG-AARAV"].source_doc_ids == ["surgeon_estimate", "mri_report"]
    assert {p.person_id for p in state.people} == {"priya-sen", "aarav-sen"}
    assert {d.doc_id for d in state.documents} == {k.value for k in DocumentKind}
