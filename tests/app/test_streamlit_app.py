"""The Streamlit app, driven headlessly. Replay mode only: no network, no API key."""

import sys

import pytest
from streamlit.testing.v1 import AppTest

from duco.config import REPO_ROOT, get_settings

APP_DIR = REPO_ROOT / "app"
APP = str(APP_DIR / "streamlit_app.py")
TIMEOUT = 120

# The app's modules sit next to its script, which is on the path when Streamlit runs it.
sys.path.insert(0, str(APP_DIR))
import ui_runner  # noqa: E402


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("DUCO_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setenv("DUCO_UI_SYNC", "1")
    monkeypatch.setenv("DUCO_UI_PNG", "0")
    monkeypatch.setenv("DUCO_LETTER_PDF", "0")
    get_settings.cache_clear()
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    assert not at.exception
    yield at
    get_settings.cache_clear()


def _button(at: AppTest, label: str):
    return next(b for b in at.button if b.label == label)


def _metrics(at: AppTest) -> dict[str, str]:
    return {m.label: m.value for m in at.metric}


def _subheaders(at: AppTest) -> list[str]:
    return [s.value for s in at.subheader]


def _run(at: AppTest, variant: str | None = None) -> AppTest:
    assert at.sidebar.radio(key="mode").value == "Replay"
    if variant:
        at.sidebar.selectbox(key="variant").select(variant)
    at.sidebar.button(key="run").click()
    return at.run()


def test_the_welcome_page_offers_replay_and_every_variant(app):
    assert app.sidebar.radio(key="mode").value == "Replay"
    variants = app.sidebar.selectbox(key="variant").options
    assert {"none", "blurred_invoice", "single_policy", "oop_only"} <= set(variants)
    assert any("Run the agent" in b.label for b in app.sidebar.button)


def test_main_case_pauses_for_approval_then_shows_the_summary(app):
    _run(app)
    assert not app.exception
    # Paused at the gate: the numbers are already visible, nothing has been sent.
    assert _metrics(app)["You pay in total"] == "₹6,000"
    assert _metrics(app)["Paid upfront"] == "₹79,500"
    assert "Your approval is needed" in _subheaders(app)

    _button(app, "Approve and send").click()
    app.run()
    assert not app.exception
    metrics = _metrics(app)
    assert metrics["You pay in total"] == "₹6,000"
    assert metrics["Paid upfront"] == "₹79,500"
    assert metrics["Plan A sum insured left"] == "₹90,500"
    assert metrics["Plan B sum insured left"] == "₹2,50,500"
    assert "Your approval is needed" not in _subheaders(app)
    assert {"Breakdown", "Cost flow", "You pay", "Letters", "Audio", "Trace"} <= {
        t.label for t in app.tabs
    }
    assert any("Hash chain verified" in s.value for s in app.success)
    assert not any("US comparison" in w.value for w in app.warning)


def test_declining_the_approval_sends_nothing(app):
    _run(app)
    _button(app, "Decline").click()
    app.run()
    assert not app.exception
    assert any("nothing was sent" in w.value for w in app.warning)


def test_blurred_invoice_shows_the_human_review_form(app):
    _run(app, "blurred_invoice")
    assert not app.exception
    assert "A person needs to look at this" in _subheaders(app)
    totals = [n for n in app.number_input if n.label == "Stated total (₹)"]
    assert totals and totals[0].value == 3000.0
    assert {"Continue with corrections", "Stop: I'll handle it"} <= {b.label for b in app.button}
    assert not app.metric  # nothing is settled yet


def test_correcting_the_total_resumes_the_run_to_approval(app):
    _run(app, "blurred_invoice")
    [total] = [n for n in app.number_input if n.label == "Stated total (₹)"]
    total.set_value(30000.0)
    _button(app, "Continue with corrections").click()
    app.run()
    assert not app.exception
    assert "Your approval is needed" in _subheaders(app)
    assert _metrics(app)["You pay in total"] == "₹6,000"


def test_stopping_human_review_hands_the_case_over(app):
    _run(app, "blurred_invoice")
    _button(app, "Stop: I'll handle it").click()
    app.run()
    assert not app.exception
    assert any("took the case over" in w.value for w in app.warning)


def test_outputs_that_were_not_requested_are_explained(app):
    _run(app, "oop_only")
    assert not app.exception
    assert _metrics(app)["You pay in total"] == "₹6,000"
    infos = " ".join(i.value for i in app.info)
    assert "Pre-authorization letters were not requested" in infos
    assert "audio briefing was not requested" in infos


def test_upload_names_must_match_the_document_kinds():
    found, problems = ui_runner.check_uploads(
        ["pt_invoice.png", "mri_report.pdf", "surgeon_estimate.jpg", "voice_transcript.txt"]
    )
    assert len(found) == 4 and problems == []
    _, problems = ui_runner.check_uploads(["invoice.png", "mri_report.png", "pt_invoice.png"])
    text = " ".join(problems)
    assert "invoice.png" in text and "mri_report must be .pdf" in text
    assert "Missing surgeon_estimate" in text and "Missing voice_transcript" in text


def test_rupees_convert_to_whole_paise_without_float_drift():
    assert ui_runner.rupees_to_paise(30000.0) == 3000000
    assert ui_runner.rupees_to_paise(0.29) == 29
    assert ui_runner.rupees_to_paise(1234.56) == 123456
