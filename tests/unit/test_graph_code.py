"""The real coding nodes: evidence from the claim's documents, targeted re-codes, review flags."""

from duco import llm
from duco.graph import replay
from duco.graph.build import run_case
from duco.graph.nodes import code
from duco.graph.trace import read_trace
from duco.insurers import load_plan_schedules, load_providers
from duco.perception.assemble import assemble
from duco.schemas import CodingDecision, TraceEventType


def _path(trace_path):
    return [e.node for e in read_trace(trace_path) if e.event is TraceEventType.NODE_ENTER]


def _codes(state):
    return {
        c.claim_id: [(i.line_id, i.cpt, i.icd10cm, i.who_icd10) for i in c.line_items]
        for c in state.cases
    }


def test_the_replayed_coder_reproduces_the_fixture_codes(tmp_path, cases):
    state, _ = run_case(runs_dir=tmp_path, png=False)
    assert _codes(state) == {
        c.claim_id: [(i.line_id, i.cpt, i.icd10cm, i.who_icd10) for i in c.line_items]
        for c in cases
    }


def test_evidence_is_the_claims_own_findings_and_diagnosis():
    pt = replay.reading("pt_invoice")
    mri = replay.reading("mri_report")
    estimate = replay.reading("surgeon_estimate")
    extractions = {"pt_invoice": pt, "mri_report": mri, "surgeon_estimate": estimate}
    built = assemble(extractions, load_plan_schedules(), load_providers())
    surgery = next(c for c in built.cases if c.claim_id == "CLM-SURG-AARAV")
    evidence = code.case_evidence(surgery, extractions)
    sources = {e.source for e in evidence}
    assert sources == {"surgeon_estimate", "mri_report"}
    assert len([e for e in evidence if e.source == "mri_report"]) == len(mri.findings)


class FlakyCoder:
    """Codes the surgery with a code it was never offered once, then follows the hint."""

    def __init__(self):
        self.calls = []

    def __call__(self, system, content):
        text = content[0]["text"]
        claim = text.split()[1]
        self.calls.append((claim, "failed these checks" in text))
        decision = replay.replay_chooser(system, content)
        if claim == "CLM-SURG-AARAV" and "failed these checks" not in text:
            bad = decision.choices[0].model_copy(update={"code": "29880"})
            return CodingDecision(choices=[bad, *decision.choices[1:]])
        return decision


def test_a_bad_code_re_codes_only_that_claim_with_the_hint(tmp_path, cases):
    flaky = FlakyCoder()
    state, trace_path = run_case(
        runs_dir=tmp_path, png=False, services=replay.services(chooser=flaky)
    )
    path = _path(trace_path)
    assert path[3:8] == [
        "clinical_code",
        "verify_codes",
        "clinical_code",
        "verify_codes",
        "fetch_coverage",
    ]
    assert flaky.calls == [
        ("CLM-PT-PRIYA", False),
        ("CLM-SURG-AARAV", False),
        ("CLM-SURG-AARAV", True),
    ]
    assert state.retries["clinical_code"] == 1
    assert _codes(state)["CLM-SURG-AARAV"] == [
        (i.line_id, i.cpt, i.icd10cm, i.who_icd10) for i in cases[1].line_items
    ]


def test_a_review_flag_keeps_the_code_at_lower_confidence_and_moves_on(tmp_path):
    def unsure(system, content):
        decision = replay.replay_chooser(system, content)
        if "CLM-PT-PRIYA" in content[0]["text"]:
            return decision.model_copy(
                update={"needs_human_review": ["97161: evaluation complexity is inferred"]}
            )
        return decision

    state, trace_path = run_case(
        runs_dir=tmp_path, png=False, services=replay.services(chooser=unsure)
    )
    assert "human_review" not in _path(trace_path)
    pt = next(c for c in state.cases if c.claim_id == "CLM-PT-PRIYA")
    flagged = [a for a in pt.code_assignments if a.code == "97161"]
    assert flagged and all(a.confidence == 0.5 for a in flagged)
    reasons = [e.reason for e in read_trace(trace_path) if e.node == "clinical_code"]
    assert any("flagged for review" in (r or "") for r in reasons)


def test_an_unreachable_coder_goes_to_a_human(tmp_path):
    def offline(system, content):
        raise llm.LLMCacheMiss("no cached response (offline mode)")

    state, trace_path = run_case(
        runs_dir=tmp_path, png=False, services=replay.services(chooser=offline)
    )
    assert _path(trace_path)[3:6] == ["clinical_code", "verify_codes", "human_review"]
    assert {i.check for i in state.validation_errors} >= {"coder_unavailable"}
