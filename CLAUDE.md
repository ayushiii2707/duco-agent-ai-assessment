# CLAUDE.md

DuCO-Agent: an agentic, multi-modal system for Coordination of Benefits (COB) across two Indian health insurance plans (Priya and Aarav Sen, dual coverage). It ingests 4 mock files: a PT invoice image, an MRI PDF, a surgeon estimate image and a voice transcript. It determines the primary and secondary payer, calculates exact INR out-of-pocket, generates pre-auth letters for both insurers, and renders a cost-flow visual and an audio briefing.

Evaluation priorities:
- Agentic autonomy & control flow: 40%
- Multi-modal integration: 20%
- Math & compliance accuracy: 20%
- Output aesthetics & usability: 20%

**Read [docs/PLAN.md](docs/PLAN.md) before starting any task.** It holds the architecture, mock plan terms, golden expected numbers and contracts. Other references:
- Key decisions: [docs/adr/](docs/adr/).
- Project rules: `.claude/rules/`.
- Domain skills: `cob-india` (multi-policy settlement under IRDAI) and `clinical-coding` (ICD-10/CPT). Use them whenever you touch those areas.
- Jurisdiction: India. IRDAI rules bind; US NAIC rules are only a labelled comparator.

## Workflow log (required)
After every meaningful step, append a numbered entry to [WORKFLOW.md](WORKFLOW.md). A meaningful step is a decision, research, a verification, a human judgement call, a change of plan, or a finished feature.
- Format: a short title, then **What:**, **Why:**, and **Human call:** when a human decided something.
- Plain language, 3–8 lines per entry, no jargon dumps. Describe what was done and why, never *who* did it.
- Never include secrets, tokens, or details of how the team is organised.
- Update the "Quick revision" questions at the end when a new decision is worth explaining in an interview.

## Setup
- Run `scripts/setup-dev.sh` once per clone. It enables the hooks in `.githooks/`, which block commits and pushes to `main` and reject non-Conventional commit messages. Never bypass them with `--no-verify`.
- Secrets (API keys, tokens) live only in `.env` or local git config. Never commit them.

## Commands
- `scripts/setup-dev.sh`: one-time clone setup (git hooks)
- `uv sync`: install Python 3.13 and every dependency from `uv.lock`
- `uv run python -m duco run`: run the agent on the case; prints the summary and writes `runs/<id>/trace.jsonl`
- `uv run python -m duco run --replay --approve`: the same, offline from a fresh clone: reads and codes with the recorded live replies (no API key, no cache)
- `uv run python -m duco run --variant <name> --approve`: a scenario variant from `scenarios/` (e.g. `blurred_invoice`, `single_policy`), offline
- `uv run python -m duco resume <run_id> [--approve | --answer '<json>']`: answer a paused run (approval or human review) from any process; checkpoints live in `runs/<id>/checkpoints.sqlite`, options in `runs/<id>/run.json`
- `uv run streamlit run app/streamlit_app.py`: the web app: run a case, answer the approval and review pauses, read the results (replay mode works offline)
- `uv run pytest`: all tests (`tests/golden` holds the PLAN §4 numbers, checked against the COB engine)
- `uv run ruff check && uv run ruff format --check`: lint and format, as CI runs them
- LLM calls: copy `.env.example` to `.env` and set `OPENAI_API_KEY`. Replies are cached in `.llm_cache/`; `DUCO_OFFLINE=1` replays the cache only (tests always do)
- Fixtures for building a module before its upstream exists: `tests/fixtures/` (loaders in `tests/conftest.py`)
