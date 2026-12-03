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

## Setup
- Run `scripts/setup-dev.sh` once per clone. It enables the hooks in `.githooks/`, which block commits and pushes to `main` and reject non-Conventional commit messages. Never bypass them with `--no-verify`.
- Secrets (API keys, tokens) live only in `.env` or local git config. Never commit them.

## Commands
The toolchain arrives with the scaffold PR; update this section when it lands.
- `scripts/setup-dev.sh`: one-time clone setup
