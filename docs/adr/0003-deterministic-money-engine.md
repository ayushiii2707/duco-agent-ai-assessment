# ADR-0003: All money is computed by a deterministic engine in integer paise

- Status: Accepted
- Date: 2026-12-04

## Context
Mathematical accuracy is 20% of the evaluation. LLMs are unreliable at arithmetic and at applying multi-step benefit rules. Payer industry practice, and open-source claims agents such as claimsrouter-ai, keep calculation in rules engines and use the LLM only to interpret questions and explain answers that have already been validated.

## Decision
- `duco/cob/` is pure Python. Money is held as `int` paise; percentages are applied with `Decimal` and `ROUND_HALF_UP`; amounts are displayed with Indian digit grouping (₹4,50,000).
- The engine is exposed to the graph as a tool.
- Every result passes invariant checks:
  - payments + out-of-pocket = billed;
  - no payer exceeds its independent payable;
  - the second payer never exceeds the remaining balance;
  - nothing is negative;
  - accumulators only increase;
  - caps are never exceeded.
- Results are also cross-checked against the mock insurer's own adjudication.
- The engine is built test-first against hand-computed golden cases (docs/PLAN.md §4).

## Consequences
- The numbers are reproducible and auditable, and an invariant failure is a routable graph event rather than a silent error.
- Narration (the briefing, letters, explanations) may only quote numbers taken from the engine's output.
