"""The synthetic inputs must say exactly what the fixtures (and so PLAN §4) assume."""

import re
from datetime import date
from pathlib import Path

import pytest
from PIL import Image
from pypdf import PdfReader

from duco.config import REPO_ROOT
from scripts import generate_inputs as gen
from tests.conftest import load_fixture


@pytest.fixture(scope="module")
def fixture_cases():
    return {c["claim_id"]: c for c in load_fixture("extracted_cases.json")["cases"]}


@pytest.fixture(scope="module")
def generated(tmp_path_factory):
    return gen.generate(tmp_path_factory.mktemp("inputs"))


def _squash(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def test_file_names_match_the_fixture_documents(generated):
    documents = load_fixture("extracted_cases.json")["documents"]
    assert {d["doc_id"]: Path(d["path"]).name for d in documents} == {
        kind: path.name for kind, path in generated.items()
    }


def test_pt_invoice_content_matches_the_fixture(fixture_cases):
    case = fixture_cases["CLM-PT-PRIYA"]
    assert [line.qty for line in gen.PT_LINES] == [li["units"] for li in case["line_items"]]
    assert [line.amount_rupees * 100 for line in gen.PT_LINES] == [
        li["amount_paise"] for li in case["line_items"]
    ]
    assert sum(line.amount_rupees for line in gen.PT_LINES) * 100 == case["total_paise"]
    assert [d.isoformat() for d in gen.PT_SESSIONS] == case["service_dates"]
    assert case["provider"]["name"] == gen.PT_PROVIDER


def test_estimate_content_matches_the_fixture(fixture_cases):
    case = fixture_cases["CLM-SURG-AARAV"]
    assert [line.amount_rupees * 100 for line in gen.EST_LINES] == [
        li["amount_paise"] for li in case["line_items"]
    ]
    assert date.fromisoformat(case["planned_date"]) == gen.EST_PLANNED
    assert case["length_of_stay_days"] == gen.EST_STAY_DAYS
    assert f"₹{case['room_rent_per_day_paise'] // 100:,}/day" in gen.EST_ROOM
    assert case["provider"]["name"] == gen.HOSPITAL


def test_estimate_marked_column_is_the_fixture_case(fixture_cases):
    case = fixture_cases["CLM-SURG-AARAV"]
    chosen = next(o for o in gen.EST_OPTIONS if o.name == gen.EST_CHOSEN)
    assert [r * 100 for r in chosen.line_rupees] == [
        li["amount_paise"] for li in case["line_items"]
    ]
    assert chosen.total_rupees * 100 == case["total_paise"]
    assert chosen.bed_rupees * 100 == case["room_rent_per_day_paise"]
    assert case["room_category"].startswith(gen.EST_CHOSEN.split()[0])


def test_estimate_other_columns_are_a_real_trap(schedules):
    """Reading the wrong bed-category column must change the answer, not just the label."""
    chosen = next(o for o in gen.EST_OPTIONS if o.name == gen.EST_CHOSEN)
    others = [o for o in gen.EST_OPTIONS if o is not chosen]
    assert len({o.total_rupees for o in gen.EST_OPTIONS}) == len(gen.EST_OPTIONS)
    caps = {pid: s.room_rent_cap.per_day_paise for pid, s in schedules.items()}
    assert all(chosen.bed_rupees * 100 <= cap for cap in caps.values())
    assert any(o.bed_rupees * 100 > caps["PLAN-B"] for o in others)


def test_mri_quotes_are_on_the_expected_pages(generated):
    pages = [_squash(p.extract_text()) for p in PdfReader(generated["mri_report"]).pages]
    assert len(pages) == 2
    for finding in gen.MRI_FINDINGS.values():
        assert _squash(finding) in pages[0]
    for item in gen.MRI_IMPRESSION:
        assert _squash(item) in pages[1]
    # Laterality is stated, never left to inference.
    assert "MRI RIGHT KNEE" in pages[0] and "right knee" in pages[1]


def test_transcript_carries_every_intent(generated):
    text = generated["voice_transcript"].read_text().lower()
    for phrase in (
        "which insurance should we use first",
        "from our own pocket",
        "upfront",
        "pre-authorization letters",
        "picture showing where the money goes",
        "audio summary",
        "hindi",
    ):
        assert phrase in text


@pytest.mark.parametrize(
    ("kind", "size"), [("pt_invoice", gen.A4), ("surgeon_estimate", (1700, 2200))]
)
def test_images_fit_the_vision_input_limit(generated, kind, size):
    image = Image.open(generated[kind])
    assert image.size == size and max(image.size) <= 2576


def test_text_inputs_are_reproducible(generated):
    for kind in ("mri_report", "voice_transcript"):
        committed = REPO_ROOT / "inputs" / generated[kind].name
        assert committed.read_bytes() == generated[kind].read_bytes()


def test_generation_leaves_no_augraphy_cache_behind(generated):
    assert not (REPO_ROOT / "augraphy_cache").exists()
