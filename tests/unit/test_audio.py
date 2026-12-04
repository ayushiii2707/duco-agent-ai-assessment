"""Audio briefing: facts from the engine, the readability gate, the retry and speech fallback."""

import json
from datetime import date

import pytest

from duco.outputs import audio
from duco.outputs.audio import (
    Briefing,
    briefing_facts,
    compose,
    gate,
    mp3_seconds,
    rupees_in_words,
    script_en,
    script_hi,
    spell_amounts,
    spoken_sha256,
    write_briefing,
)
from duco.schemas import Severity, TraceEventType
from tests.unit.letter_state import letter_state

TODAY = date(2026, 12, 4)
RUPEE = 100


@pytest.fixture(scope="module")
def state():
    return letter_state(with_readings=False)


@pytest.fixture(scope="module")
def facts(state):
    return briefing_facts(state, today=TODAY)


def _rupees(n: int) -> int:
    return n * RUPEE


# -- facts match the golden numbers (docs/PLAN.md §4) -----------------------------------


def test_facts_match_golden_numbers(facts):
    assert facts.upfront == _rupees(79_500)
    assert facts.final == _rupees(6_000)
    assert facts.lowest_si == ("PLAN-A", _rupees(90_500))
    physio, surgery = facts.claims
    assert (physio.who, physio.kind, physio.final) == ("Priya", "physio", _rupees(6_000))
    assert physio.reimbursed == [("PLAN-A", _rupees(9_000)), ("PLAN-B", _rupees(15_000))]
    assert physio.file_by == date(2026, 12, 20)
    assert (surgery.who, surgery.kind, surgery.body_part) == ("Aarav", "surgery", "knee")
    assert surgery.cashless == [("PLAN-A", _rupees(4_00_500))]
    assert surgery.reimbursed == [("PLAN-B", _rupees(49_500))]
    assert surgery.notify_by == date(2026, 12, 13)
    assert surgery.file_within_days == 30


def test_english_script_states_the_golden_numbers(facts):
    text = script_en(facts).text
    for phrase in (
        "₹79,500",
        "your share is ₹6,000",
        "Plan A will pay ₹4,00,500 of it straight to the hospital",
        "You pay ₹49,500 when Aarav goes home, and Plan B then pays all of that back",
        "Plan A will have ₹90,500 left",
        "by 13 December",
        "Send Priya's claim to both plans by 20 December",
        "We assumed these time limits from the plan terms; they are not set by law.",
    ):
        assert phrase in text


def test_hindi_script_states_the_same_amounts_and_dates(facts):
    en, hi = script_en(facts), script_hi(facts)
    assert sorted(hi.amounts) == sorted(en.amounts)
    assert "13 दिसंबर" in hi.text and "20 दिसंबर" in hi.text
    assert "क़ानून से तय नहीं" in hi.text


def test_unbalanced_claim_is_refused(state):
    strategy = state.strategies[0].model_copy(deep=True)
    strategy.adjudications[0].member_oop_paise += 1
    broken = state.model_copy(update={"strategies": [strategy, *state.strategies[1:]]})
    with pytest.raises(ValueError, match="do not add up"):
        briefing_facts(broken, strategy.strategy_id, today=TODAY)


# -- amounts as a listener hears them -----------------------------------------------------


@pytest.mark.parametrize(
    ("rupees", "words"),
    [
        (0, "zero"),
        (9, "nine"),
        (21, "twenty-one"),
        (100, "one hundred"),
        (6_000, "six thousand"),
        (79_500, "seventy-nine thousand five hundred"),
        (4_00_500, "four lakh five hundred"),
        (4_50_000, "four lakh fifty thousand"),
        (1_23_45_678, "one crore twenty-three lakh forty-five thousand six hundred seventy-eight"),
        (100_00_00_000, "one hundred crore"),
    ],
)
def test_rupees_in_words(rupees, words):
    assert rupees_in_words(rupees) == words


def test_spelled_amounts_keep_their_punctuation():
    assert spell_amounts("It was ₹30,000, and ₹4,00,500.") == (
        "It was thirty thousand rupees, and four lakh five hundred rupees."
    )


def test_spoken_english_has_no_symbols_left(facts):
    spoken = script_en(facts).spoken
    assert "₹" not in spoken
    assert "four lakh fifty thousand rupees, and" in spoken


# -- the gate -----------------------------------------------------------------------------


def _checks(issues):
    return {i.check for i in issues}


def test_case_scripts_pass_the_gate(facts):
    en = script_en(facts)
    r, issues = gate(en, facts)
    assert issues == []
    assert 6 <= r.fk_grade <= 8 and 6 <= r.smog_grade <= 8
    assert gate(script_hi(facts), facts, reference=en)[1] == []


def test_gate_fails_a_hard_reading_grade(facts):
    hard = Briefing(
        "en",
        "full",
        [
            "Reimbursement eligibility necessitates comprehensive documentation of "
            "hospitalisation, investigations and consultations.",
            "Administrative irregularities invariably complicate subsequent adjudication.",
        ],
    )
    issues = gate(hard, facts)[1]
    assert "reading_grade" in _checks(issues)
    assert all(i.retryable for i in issues)


def test_gate_fails_a_too_simple_reading_grade(facts):
    assert "reading_grade" in _checks(gate(Briefing("en", "full", ["We go. It is ok."]), facts)[1])


def test_gate_fails_a_long_sentence(facts):
    sentence = " ".join(["the plan pays"] * 10) + "."
    assert "sentence_length" in _checks(gate(Briefing("en", "full", [sentence]), facts)[1])


def test_gate_fails_a_long_briefing(facts):
    long = Briefing("en", "full", ["You pay the bill and the plan pays you back."] * 30)
    assert "duration" in _checks(gate(long, facts)[1])


def test_gate_catches_an_amount_the_engine_did_not_produce(facts):
    wrong = Briefing("en", "full", ["You pay ₹79,000 first."])
    [issue] = [i for i in gate(wrong, facts)[1] if i.check == "amount_unverified"]
    assert not issue.retryable and issue.severity is Severity.ERROR
    assert "₹79,000" in issue.message


def test_gate_catches_hindi_amounts_that_differ_from_english(facts):
    en = script_en(facts)
    hi = script_hi(facts)
    dropped = Briefing("hi", "full", [s for s in hi.sentences if "₹90,500" not in s])
    assert "amount_parity" in _checks(gate(dropped, facts, reference=en)[1])


# -- compose: retry and human review ------------------------------------------------------


def test_compose_passes_at_full_for_both_languages(facts):
    composed = compose(facts)
    assert composed.level == "full"
    assert composed.issues == []
    assert {r.briefing.level for r in composed.scripts.values()} == {"full"}
    assert composed.trace[-1].event is TraceEventType.DECISION


def test_compose_retries_every_language_with_the_shorter_script(facts, monkeypatch):
    hi_full = audio.measure(script_hi(facts)).seconds
    monkeypatch.setattr(audio, "MAX_SECONDS", hi_full - 1)  # only the Hindi full script misses
    composed = compose(facts)
    assert composed.level == "short"
    assert composed.issues == []
    events = [e.event for e in composed.trace]
    assert events.count(TraceEventType.RETRY) == 1
    retry = next(e for e in composed.trace if e.event is TraceEventType.RETRY)
    assert "hi briefing (full)" in retry.detail["reasons"][0]
    assert {r.briefing.level for r in composed.scripts.values()} == {"short"}
    en, hi = composed.scripts["en"].briefing, composed.scripts["hi"].briefing
    assert sorted(en.amounts) == sorted(hi.amounts)


def test_compose_hands_what_is_left_to_a_person(facts, monkeypatch):
    monkeypatch.setattr(audio, "MAX_SECONDS", 10.0)
    composed = compose(facts)
    assert composed.level == "short"
    assert {i.check for i in composed.issues} == {"duration"}
    assert all(i.severity is Severity.WARNING and not i.retryable for i in composed.issues)
    assert "human review" in composed.trace[-1].reason


def test_compose_stops_on_an_injected_wrong_amount(facts, monkeypatch):
    def bad(f, level="full"):
        b = script_en(f, level)
        return Briefing(b.language, level, [s.replace("₹79,500", "₹97,500") for s in b.sentences])

    monkeypatch.setitem(audio.SCRIPTS, "en", bad)
    composed = compose(facts)
    assert composed.level == "full"  # a wrong amount is not retried into a shorter script
    assert "amount_unverified" in {i.check for i in composed.scripts["en"].issues}
    assert not any(e.event is TraceEventType.RETRY for e in composed.trace)


# -- speech and the committed fallback -----------------------------------------------------


def _fake_mp3(seconds: float) -> bytes:
    return b"\xff" * int(seconds * audio.MP3_BITS_PER_SECOND / 8)


def test_write_briefing_writes_scripts_and_audio(state, tmp_path):
    calls = []

    def synthesise(text, voice):
        calls.append(voice)
        return _fake_mp3(60)

    out = write_briefing(state, tmp_path, today=TODAY, synthesise=synthesise, offline=False)
    assert calls == ["en-IN-NeerjaNeural", "hi-IN-SwaraNeural"]
    kinds = sorted((a.kind, a.language) for a in out.artifacts)
    assert kinds == [
        ("audio", "en"),
        ("audio", "hi"),
        ("audio_script", "en"),
        ("audio_script", "hi"),
    ]
    assert "₹79,500" in (tmp_path / "briefing_en.txt").read_text(encoding="utf-8")
    assert mp3_seconds((tmp_path / "briefing_hi.mp3").read_bytes()) == 60.0
    assert out.issues == [] and out.notes == []
    speech = [e for e in out.trace if e.reason.endswith("briefing audio")]
    assert [e.detail["source"] for e in speech] == ["edge-tts", "edge-tts"]


def test_speech_failure_falls_back_to_the_committed_mp3(state, tmp_path):
    def broken(text, voice):
        raise ConnectionError("no network")

    out = write_briefing(state, tmp_path, today=TODAY, synthesise=broken, offline=False)
    audio_files = [a for a in out.artifacts if a.kind == "audio"]
    assert len(audio_files) == 2
    assert all("pre-rendered" in a.description for a in audio_files)
    assert any("speech failed" in n for n in out.notes)


def test_offline_uses_the_committed_mp3_without_calling_speech(state, tmp_path):
    def never(text, voice):
        raise AssertionError("speech must not be called offline")

    out = write_briefing(state, tmp_path, today=TODAY, synthesise=never, offline=True)
    assert sum(a.kind == "audio" for a in out.artifacts) == 2


def test_committed_mp3s_match_the_case_script_and_fit_the_time(facts):
    composed = compose(facts)
    for language, result in composed.scripts.items():
        meta = json.loads((audio.PRERENDERED / f"briefing_{language}.json").read_text("utf-8"))
        data = (audio.PRERENDERED / f"briefing_{language}.mp3").read_bytes()
        assert meta["sha256"] == spoken_sha256(result.briefing)
        assert meta["seconds"] == mp3_seconds(data) <= audio.MAX_SECONDS


def test_a_stale_mp3_is_not_played(state, tmp_path):
    stale = tmp_path / "prerendered"
    stale.mkdir()
    for language in ("en", "hi"):
        (stale / f"briefing_{language}.mp3").write_bytes(_fake_mp3(30))
        meta = {"sha256": "0" * 64, "voice": audio.VOICES[language]}
        (stale / f"briefing_{language}.json").write_text(json.dumps(meta))
    out = write_briefing(state, tmp_path / "run", today=TODAY, offline=True, prerendered_dir=stale)
    assert not any(a.kind == "audio" for a in out.artifacts)
    assert all("no pre-rendered MP3 matches" in n for n in out.notes)


def test_a_wrong_amount_is_never_voiced(state, tmp_path, monkeypatch):
    def bad(f, level="full"):
        b = script_en(f, level)
        return Briefing(b.language, level, [s.replace("₹6,000", "₹60,000") for s in b.sentences])

    monkeypatch.setitem(audio.SCRIPTS, "en", bad)
    out = write_briefing(
        state, tmp_path, today=TODAY, synthesise=lambda t, v: _fake_mp3(30), offline=False
    )
    assert not any(a.kind == "audio" for a in out.artifacts)
    assert {i.check for i in out.issues} >= {"amount_unverified", "amount_parity"}


def test_long_audio_is_flagged_for_review(state, tmp_path):
    out = write_briefing(
        state, tmp_path, today=TODAY, synthesise=lambda t, v: _fake_mp3(95), offline=False
    )
    assert {i.check for i in out.issues} == {"audio_duration"}
    assert all(i.severity is Severity.WARNING for i in out.issues)
