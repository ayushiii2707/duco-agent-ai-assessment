# Changelog

All notable changes to this project are recorded here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html). Each release is a `vX.Y.Z` tag on a merge commit on `main`.

## [1.0.0] - 2026-12-04

The first complete release: the agent reads the four mock documents, settles the case across both policies under IRDAI rules, files the claims and pre-auths after a person approves, and delivers the letters, charts and audio briefing.

### Added
- **Agent graph** (one LangGraph `StateGraph`, ADR-0001): routing by task plan, check results and insurer replies, bounded retry loops, a human-review interrupt with corrections, an approval interrupt before anything is sent, and the insurer query loop (#23, #24, #33, #35, #40).
- **Durable runs:** every step is checkpointed to `runs/<run_id>/`, and `duco resume` continues a paused run in a new process (#41).
- **Offline replay:** `duco run --replay` reruns the case on the recorded model replies, so no network or API key is needed (#36).
- **Reading the documents:** the MRI report (PDF) and voice transcript, the bill images (hunter and mapper passes with a second, independent reading), and claim cases assembled only from verified readings (#11, #14, #18, #28, #32).
- **Clinical coding:** retrieve-then-rank over local ICD-10 and CPT tables, with a crosswalk check (#6, #7).
- **Settlement engine** in integer paise: the IRDAI settlement order, every payer ordering ranked, invariants checked on every adjudication (#12, ADR-0002, ADR-0003), and a labelled US NAIC comparator (#42).
- **Mock insurer API** (FHIR resources) with scenario-driven fault injection and a typed client with retries (#15).
- **Outputs:** cost-flow Sankey, you-pay bar and breakdown page (#19); pre-auth letters checked against the Part C checklist (#20, #21); audio briefing in English and Hindi (#22).
- **Scenario variants:** six variants beyond the main case, each taking its own route or settling differently (#38).
- **Streamlit app** with a live trace and the approval and review forms (#44).
- **Docs:** architecture plan, ADRs, README and the definition of done with evidence (#2, #45, #46).

### Changed
- The LLM gateway moved to the OpenAI Responses API; `OPENAI_API_KEY` replaces the earlier key name (#25, #26, ADR-0004).

### Fixed
- The you-pay chart no longer cuts off its row names.
- The pre-push hook checks tags as releases (`vX.Y.Z`) or archived branches (`archive/<branch>`) instead of rejecting every tag as a badly named branch.
- Letter PDFs can be turned off with `DUCO_LETTER_PDF=0` where WeasyPrint crashes (#37).
- IRDAI ¶18(a) is quoted from the recorded regulations (#30).

[1.0.0]: https://github.com/ayushiii2707/duco-agent-ai-assessment/releases/tag/v1.0.0
