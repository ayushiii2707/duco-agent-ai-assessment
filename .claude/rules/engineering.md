# Engineering rules

## Money and math (graded: mathematical & compliance accuracy)
- The LLM never computes money. All amounts come from the deterministic engine in `duco/cob/`.
- Store money as integer **paise** (`int`). Apply percentages with `Decimal` and `ROUND_HALF_UP` to whole paise. Never use `float` for money.
- Display INR with Indian digit grouping: `₹4,50,000`, `₹1,08,000`.
- Every adjudication must satisfy the invariants in `duco/cob/invariants.py`:
  - payer payments + member OOP == billed
  - no payer pays more than its own benefit
  - the secondary payer never pays more than the remaining balance
  - no negative amounts
  - accumulators never decrease
  - sum insured and sublimits are never exceeded
- Settlement follows the IRDAI order (docs/PLAN.md §2.3):
  - admissible (sub-limits first)
  - deductible
  - co-pay
  - sum-insured/wallet cap
- The second insurer pays `min(balance, its independent payable)`. Use the `cob-india` skill.
- Use Indian terminology in outputs: "co-pay", not "coinsurance". Label every assumed policy term as an assumption.
- If you change plan terms (`duco/insurers/plans/*.json`), recompute the golden values by hand and update the golden tests and docs/PLAN.md §3–4 in the same PR.

## Agent design (graded: agentic autonomy, 40%)
- Every graph node is a pure-ish function `(state) -> partial state update`, with unit tests.
- Validate every LLM output with deterministic checks before it is used. A failed check routes to a retry or reflection loop with a bounded retry count, and then to human review.
- Log every node transition, tool call, retry and decision to the run trace. If it isn't in the trace, graders won't see it.
- Routing must depend on state (task plan, confidence, validation results, API responses). Do not hardcode a linear sequence.

## LLM usage
- Call LLMs only through `duco/llm.py`. It handles the model choice, structured (JSON/Pydantic) output and the on-disk response cache. Tests must not hit the network.
- Ask for structured output against the Pydantic schemas in `duco/schemas.py`. Never parse free text with regex when a schema can be used.

## Clinical and compliance content
- Every ICD-10/CPT code must exist in `duco/clinical/data/`. An ICD-10 code must support the CPT it is paired with (crosswalk). Use the `clinical-coding` skill.
- CPT descriptors are AMA-licensed: only paraphrased descriptions, only the codes we need.
- Never invent clinical facts. Missing exam findings render as `[to be completed by treating surgeon]`.
- LangGraph: build the `StateGraph` directly (ADR-0001), not Deep Agents or `create_agent`. Verify APIs against the pinned installed version.
- Regulatory statements in letters or outputs must come from `duco/compliance/regulations.md`, which records the source of each statement. Don't invent regulation text.
- All people, providers and policy numbers are fictional mock data.

## Code style
- Python 3.13, type hints everywhere, Pydantic v2 models for data crossing module boundaries.
- `ruff` for lint and format, `pytest` for tests. Keep comments sparse; explain *why*, not *what*.
- Secrets go in `.env` (gitignored). Read them via `duco/config.py`.
