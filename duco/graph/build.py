"""Wires the StateGraph (PLAN §5.1). Every node and routing decision is written to the trace."""

import secrets
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from duco import llm
from duco.clinical.coder import Chooser, llm_chooser
from duco.config import get_settings
from duco.graph.nodes import code, deliver, read, settle
from duco.graph.nodes import stubs as n
from duco.graph.trace import TraceWriter
from duco.insurers import load_providers
from duco.insurers.client import InsurerClient
from duco.outputs.letters.review import Structured
from duco.schemas import AgentState, TaskPlan, TraceEventType

NodeFn = Callable[[AgentState], dict[str, Any]]
RouterFn = Callable[[AgentState], tuple[str, str]]

NODES: dict[str, NodeFn] = {
    "verify_codes": code.verify_codes,
    "plan_orderings": settle.plan_orderings,
    "adjudicate": settle.adjudicate,
    "validate_math": settle.validate_math,
    "human_review": n.human_review,
    "approval_gate": n.approval_gate,
    "submit_preauth": n.submit_preauth,
    "handle_query": n.handle_query,
    "final_answer": n.final_answer,
}


@dataclass(frozen=True)
class Services:
    """The LLM-backed readers and coder. Tests replay recorded live replies instead."""

    readers: read.Readers = field(default_factory=read.Readers)
    chooser: Chooser = llm_chooser


def default_services() -> Services:
    return Services()


def _traced_node(name: str, fn: NodeFn, tracer: TraceWriter) -> NodeFn:
    def node(state: AgentState) -> dict[str, Any]:
        events = [tracer.emit(TraceEventType.NODE_ENTER, node=name)]
        try:
            update = dict(fn(state))
        except Exception as exc:
            tracer.emit(TraceEventType.ERROR, node=name, reason=repr(exc))
            raise
        events += [tracer.stamp(draft, node=name) for draft in update.pop("trace", [])]
        events.append(
            tracer.emit(TraceEventType.NODE_EXIT, node=name, detail={"updated": sorted(update)})
        )
        return {**update, "trace": events}

    return node


def _traced_router(name: str, fn: RouterFn, tracer: TraceWriter) -> Callable[[AgentState], str]:
    def route(state: AgentState) -> str:
        choice, reason = fn(state)
        tracer.emit(TraceEventType.DECISION, node=name, reason=reason, detail={"next": choice})
        return choice

    return route


def build_graph(
    tracer: TraceWriter,
    *,
    insurer: InsurerClient,
    out_dir: Path,
    png: bool = True,
    reviewer: Structured | None = llm.structured,
    services: Services | None = None,
    inputs_dir: Path | None = None,
) -> CompiledStateGraph:
    """Nodes that need a service (readers, coder, insurer API, LLM reviewer, output folder)
    get it here, so the state stays plain data."""
    services = services or default_services()
    graph = StateGraph(AgentState)
    nodes: dict[str, NodeFn] = {
        **NODES,
        "intake_router": partial(
            read.intake_router,
            readers=services.readers,
            inputs_dir=inputs_dir or get_settings().inputs_dir,
        ),
        "extract": partial(read.extract, readers=services.readers),
        "verify_extraction": partial(
            read.verify_extraction, schedules=insurer.schedules, providers=load_providers()
        ),
        "clinical_code": partial(code.clinical_code, chooser=services.chooser),
        "fetch_coverage": partial(settle.fetch_coverage, insurer=insurer),
        "draft_letter": deliver.draft_letter,
        "critique_letter": partial(deliver.critique_letter, reviewer=reviewer),
        "render_outputs": partial(deliver.render_outputs, out_dir=out_dir, png=png),
    }
    for name, fn in nodes.items():
        graph.add_node(name, _traced_node(name, fn, tracer))

    def branch(source: str, router: RouterFn, targets: dict[str, str]) -> None:
        graph.add_conditional_edges(source, _traced_router(source, router, tracer), targets)

    graph.add_edge(START, "intake_router")
    graph.add_edge("intake_router", "extract")
    graph.add_edge("extract", "verify_extraction")
    branch(
        "verify_extraction",
        n.route_after_check("extract"),
        {"pass": "clinical_code", "retry": "extract", "human_review": "human_review"},
    )
    graph.add_edge("clinical_code", "verify_codes")
    branch(
        "verify_codes",
        n.route_after_check("clinical_code"),
        {"pass": "fetch_coverage", "retry": "clinical_code", "human_review": "human_review"},
    )
    branch(
        "fetch_coverage",
        n.route_after_check("fetch_coverage"),
        {"pass": "plan_orderings", "retry": "fetch_coverage", "human_review": "human_review"},
    )
    graph.add_edge("plan_orderings", "adjudicate")
    graph.add_edge("adjudicate", "validate_math")
    branch(
        "validate_math",
        n.route_after_check("adjudicate"),
        {"pass": "needs_preauth", "retry": "adjudicate", "human_review": "human_review"},
    )
    # needs_preauth is a pure routing point, kept as a node so the decision shows in the graph.
    graph.add_node("needs_preauth", _traced_node("needs_preauth", lambda _: {}, tracer))
    branch(
        "needs_preauth",
        n.needs_preauth,
        {"yes": "draft_letter", "no": "render_outputs"},
    )
    graph.add_edge("draft_letter", "critique_letter")
    branch(
        "critique_letter",
        n.route_after_critique,
        {"pass": "approval_gate", "retry": "draft_letter", "human_review": "human_review"},
    )
    graph.add_edge("approval_gate", "submit_preauth")
    branch(
        "submit_preauth",
        n.route_after_submit,
        {"query": "handle_query", "done": "render_outputs"},
    )
    graph.add_edge("handle_query", "submit_preauth")
    graph.add_edge("human_review", "final_answer")
    graph.add_edge("render_outputs", "final_answer")
    graph.add_edge("final_answer", END)
    return graph.compile()


def new_run_id() -> str:
    return f"{datetime.now(UTC):%Y%m%d-%H%M%S}-{secrets.token_hex(3)}"


def run_case(
    *,
    user_query: str = "",
    task_plan: TaskPlan | None = None,
    run_id: str | None = None,
    runs_dir: Path | None = None,
    scenario: str = "main",
    insurer: InsurerClient | None = None,
    png: bool = True,
    services: Services | None = None,
    inputs_dir: Path | None = None,
) -> tuple[AgentState, Path]:
    """Run the graph once. Returns the final state and the path of its trace.jsonl.

    The insurers are the in-process mock API under `scenario` unless a client is given.
    Output files go to runs/<id>/outputs; `png=False` skips the slow chart images.
    """
    run_id = run_id or new_run_id()
    run_dir = (runs_dir or get_settings().runs_dir) / run_id
    trace_path = run_dir / "trace.jsonl"
    insurer = insurer or InsurerClient.in_process(scenario)
    graph = build_graph(
        TraceWriter(run_id, trace_path),
        insurer=insurer,
        out_dir=run_dir / "outputs",
        png=png,
        services=services,
        inputs_dir=inputs_dir,
    )
    initial = AgentState(run_id=run_id, user_query=user_query, task_plan=task_plan)
    final = graph.invoke(initial)
    return AgentState.model_validate(final), trace_path
