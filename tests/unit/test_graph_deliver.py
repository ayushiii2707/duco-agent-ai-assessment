"""The graph drafts and checks the letters, then writes only the outputs the user asked for."""

from pathlib import Path

import pytest

from duco.config import REPO_ROOT
from duco.graph.build import approve_all, run_case
from duco.graph.nodes import deliver, routing
from duco.graph.trace import read_trace
from duco.schemas import Intent, LetterReview, TaskPlan, TraceEventType
from tests.unit.letter_state import letter_state


def _file(path: str) -> Path:
    found = Path(path)
    return found if found.is_absolute() else REPO_ROOT / found


@pytest.fixture(scope="module")
def full_run(tmp_path_factory):
    return run_case(
        run_id="deliver",
        runs_dir=tmp_path_factory.mktemp("runs"),
        png=False,
        approver=approve_all,
    )


def test_every_requested_output_is_written(full_run):
    state, trace_path = full_run
    pdfs = [o for o in state.outputs if o.kind == "letter_pdf"]
    if pdfs:  # WeasyPrint's system libraries are installed (as on CI)
        assert [x.pdf_path for x in state.letters] == [o.path for o in pdfs]
    else:
        skipped = [e.reason for e in read_trace(trace_path) if "pdf skipped" in (e.reason or "")]
        assert len(skipped) == 2
    kinds = sorted((o.kind, o.language) for o in state.outputs if o.kind != "letter_pdf")
    assert kinds == [
        ("audio", "en"),
        ("audio", "hi"),
        ("audio_script", "en"),
        ("audio_script", "hi"),
        ("breakdown", None),
        ("letter_html", None),
        ("letter_html", None),
        ("sankey", None),
        ("you_pay_bar", None),
    ]
    for output in state.outputs:
        assert _file(output.path).exists(), output.path


def test_outputs_go_to_the_run_folder(full_run):
    state, trace_path = full_run
    run_dir = trace_path.parent.resolve()
    for output in state.outputs:
        assert _file(output.path).resolve().is_relative_to(run_dir / "outputs")


def test_letters_pass_the_checklist_and_carry_the_engine_numbers(full_run):
    state, _ = full_run
    assert [x.policy_id for x in state.letters] == ["PLAN-A", "PLAN-B"]
    for letter in state.letters:
        failed = [r.item for r in letter.checklist_results if not r.passed]
        assert failed == ["clinical_review"]  # offline: no saved reviewer reply
    html = _file(next(o.path for o in state.outputs if o.kind == "letter_html")).read_text()
    assert "₹4,00,500" in html


def test_offline_clinical_review_goes_to_a_person_without_blocking(full_run):
    _, trace_path = full_run
    events = [e for e in read_trace(trace_path) if e.node == "critique_letter"]
    flagged = [e.reason for e in events if (e.reason or "").startswith("for human review")]
    assert len(flagged) == 2 and all("clinical review unavailable" in r for r in flagged)
    routed = [e for e in events if e.event is TraceEventType.DECISION and e.detail.get("next")]
    assert routed[-1].detail["next"] == "pass"


def test_audio_uses_the_committed_briefing_offline(full_run):
    state, _ = full_run
    audio = [o for o in state.outputs if o.kind == "audio"]
    assert all("pre-rendered" in o.description for o in audio)


def test_a_clean_review_passes_every_item():
    state = letter_state()
    drafted = state.model_copy(update=deliver.draft_letter(state))
    update = deliver.critique_letter(drafted, reviewer=lambda **_: LetterReview(findings=[]))
    assert update["validation_errors"] == []
    for letter in update["letters"]:
        assert all(r.passed for r in letter.checklist_results)


def test_a_failed_checklist_goes_to_a_person_not_round_the_loop():
    state = letter_state(with_readings=False)
    drafted = state.model_copy(update=deliver.draft_letter(state))
    update = deliver.critique_letter(drafted, reviewer=None)
    checks = {i.check for i in update["validation_errors"]}
    assert {"injury_documented", "mri_findings_verbatim"} <= checks
    assert all(not i.retryable for i in update["validation_errors"])
    after = drafted.model_copy(update={"validation_errors": update["validation_errors"]})
    assert routing.route_after_critique(after)[0] == "human_review"


def test_only_the_asked_outputs_are_written(tmp_path):
    plan = TaskPlan(
        intents=[Intent.OUT_OF_POCKET, Intent.AUDIO_BRIEFING], briefing_languages=["en"]
    )
    state, _ = run_case(task_plan=plan, runs_dir=tmp_path, png=False)
    kinds = sorted({(o.kind, o.language) for o in state.outputs})
    assert kinds == [
        ("audio", "en"),
        ("audio_script", "en"),
        ("breakdown", None),
        ("sankey", None),
        ("you_pay_bar", None),
    ]
    assert not state.letters


def test_audio_follows_the_planned_languages(tmp_path):
    state = letter_state()
    spoken = []

    def synthesise(text, voice):
        spoken.append(voice)
        return b"\xff" * 6000

    plan = TaskPlan(intents=[Intent.AUDIO_BRIEFING], briefing_languages=["hi"])
    update = deliver.render_outputs(
        state.model_copy(update={"task_plan": plan}),
        out_dir=tmp_path,
        synthesise=synthesise,
    )
    assert spoken == []  # tests run offline, so the committed MP3 is used
    assert [o.language for o in update["outputs"] if o.kind == "audio"] == ["hi"]
