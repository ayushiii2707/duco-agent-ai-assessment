# ADR-0001: One LangGraph StateGraph with tool nodes, not a multi-agent supervisor

- Status: Accepted
- Date: 2026-12-04

## Context
Agentic control flow is 40% of the evaluation. The tasks (extraction, coding, coverage lookup, settlement, letters, outputs) all read and write the same case state, and they depend heavily on one another.

LangChain's benchmark found a supervisor architecture underperforms a single agent at this level of complexity, because handoffs introduce "translation" errors. Anthropic reports that multi-agent systems use about 15× the tokens of chat and fit poorly where agents need shared context. The same Anthropic guidance recommends grounding each step in feedback from the environment, with bounded iteration.

## Decision
Build one `StateGraph` with typed Pydantic state:
- an LLM planner/router node;
- specialist nodes;
- conditional edges driven by tool results and validation outcomes.

Deterministic engines (settlement, code lookup, invariants, readability) are tools. Reflection loops are triggered by external checks (arithmetic, code tables, invariants, insurer API, letter checklist), not by an LLM critiquing itself.

Human review uses `interrupt()` with a checkpointer.

## Consequences
- Every decision is visible in a single trace, and the path changes with the inputs. That is what demonstrates autonomy.
- There are no handoff-serialization errors between agents, and token cost stays low.
- We forgo "multi-agent" as a talking point. We will show search (the ordering optimizer), loops and interrupts instead.
