"""Wires the StateGraph (PLAN §5.1). Every node and routing decision is written to the trace."""

import secrets
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import Enum
from functools import partial
from pathlib import Path
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.errors import GraphInterrupt
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command
from pydantic import BaseModel

from duco import llm, schemas
from duco.clinical.coder import Chooser, llm_chooser
from duco.cob.settlement import IRDAI, Rules
from duco.config import get_settings
from duco.graph.nodes import code, deliver, read, review, settle, submit
from duco.graph.nodes import routing as n
from duco.graph.trace import TraceWriter
from duco.insurers import load_providers
from duco.insurers.client import InsurerClient
from duco.outputs.letters.review import Structured
from duco.schemas import AgentState, TaskPlan, TraceEventType

NodeFn = Callable[[AgentState], dict[str, Any]]
RouterFn = Callable[[AgentState], tuple[str, str]]
Approver = Callable[[dict[str, Any]], dict[str, Any]]

NODES: dict[str, NodeFn] = {
    "verify_codes": code.verify_codes,
    "validate_math": settle.validate_math,
    "human_review": review.human_review,
    "approval_gate": submit.approval_gate,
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
        except GraphInterrupt as paused:
            # Not a failure: the run waits here for a person and this node runs again on resume.
            asks = [i.value for i in paused.args[0]] if paused.args else []
            tracer.emit(
                TraceEventType.INTERRUPT,
                node=name,
                reason="paused for a person",
                detail={"asks": asks},
            )
            raise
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
    checkpointer: BaseCheckpointSaver | None = None,
    rules: Rules = IRDAI,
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
        "plan_orderings": partial(settle.plan_orderings, rules=rules),
        "adjudicate": partial(settle.adjudicate, rules=rules),
        "submit_preauth": partial(submit.submit_preauth, insurer=insurer),
        "handle_query": partial(submit.handle_query, insurer=insurer),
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
    branch(
        "approval_gate",
        submit.route_after_approval,
        {
            "submit": "submit_preauth",
            "ask_again": "approval_gate",
            "declined": "render_outputs",
            "human_review": "human_review",
        },
    )
    branch(
        "submit_preauth",
        submit.route_after_submit,
        {
            "query": "handle_query",
            "done": "render_outputs",
            "retry": "submit_preauth",
            "human_review": "human_review",
        },
    )
    branch(
        "handle_query",
        submit.route_after_query,
        {
            "continue": "submit_preauth",
            "ask_again": "handle_query",
            "human_review": "human_review",
        },
    )
    branch(
        "human_review",
        review.route_after_review,
        {
            "stop": "final_answer",
            "ask_again": "human_review",
            "recheck": "verify_extraction",
            **{step: step for step in review.RESUMABLE},
        },
    )
    graph.add_edge("render_outputs", "final_answer")
    graph.add_edge("final_answer", END)
    return graph.compile(checkpointer=checkpointer)


def state_types() -> list[tuple[str, str]]:
    """Every model and enum the state is built from: the only types a checkpoint restores."""
    return [
        (schemas.__name__, name)
        for name, obj in vars(schemas).items()
        if isinstance(obj, type)
        and obj.__module__ == schemas.__name__
        and issubclass(obj, BaseModel | Enum)
    ]


def _serde() -> JsonPlusSerializer:
    return JsonPlusSerializer(allowed_msgpack_modules=state_types())


def new_checkpointer() -> InMemorySaver:
    return InMemorySaver(serde=_serde())


def durable_checkpointer(path: Path) -> SqliteSaver:
    """Checkpoints on disk, so a paused run can be resumed by another process."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # LangGraph may call the saver from worker threads; SqliteSaver serialises with a lock.
    return SqliteSaver(sqlite3.connect(path, check_same_thread=False), serde=_serde())


def new_run_id() -> str:
    return f"{datetime.now(UTC):%Y%m%d-%H%M%S}-{secrets.token_hex(3)}"


def approve_all(request: dict[str, Any]) -> dict[str, Any]:
    """Approves whatever the gate asks: for tests and `duco run --approve`, never a default."""
    return {"approved": True, "approver": "auto-approve (--approve)"}


def hand_over(request: dict[str, Any]) -> dict[str, Any]:
    """Answers human review with "a person takes it from here": the run ends, nothing is sent."""
    return {"action": "stop", "reviewer": "auto (hand over)"}


@dataclass
class Run:
    """A graph run that can pause at an interrupt and be resumed in the same process."""

    graph: CompiledStateGraph
    config: dict[str, Any]
    trace_path: Path
    result: dict[str, Any] = field(default_factory=dict)

    @property
    def pending(self) -> list[Any]:
        """What the paused run is asking a person, or [] when it has finished."""
        return [i.value for i in self.result.get("__interrupt__", [])]

    @property
    def state(self) -> AgentState:
        return AgentState.model_validate(self.graph.get_state(self.config).values)

    def resume(self, answer: Any) -> None:
        self.result = self.graph.invoke(Command(resume=answer), self.config)


def _open_run(
    *,
    run_id: str,
    runs_dir: Path | None,
    scenario: str,
    insurer: InsurerClient | None,
    png: bool,
    services: Services | None,
    reviewer: Structured | None,
    inputs_dir: Path | None,
    checkpointer: BaseCheckpointSaver | None,
    rules: Rules,
) -> Run:
    run_dir = (runs_dir or get_settings().runs_dir) / run_id
    trace_path = run_dir / "trace.jsonl"
    graph = build_graph(
        TraceWriter(run_id, trace_path),
        insurer=insurer or InsurerClient.in_process(scenario),
        out_dir=run_dir / "outputs",
        png=png,
        reviewer=reviewer,
        services=services,
        inputs_dir=inputs_dir,
        checkpointer=checkpointer or durable_checkpointer(run_dir / CHECKPOINTS),
        rules=rules,
    )
    return Run(graph, {"configurable": {"thread_id": run_id}}, trace_path)


CHECKPOINTS = "checkpoints.sqlite"


def start_run(
    *,
    user_query: str = "",
    task_plan: TaskPlan | None = None,
    run_id: str | None = None,
    runs_dir: Path | None = None,
    scenario: str = "main",
    insurer: InsurerClient | None = None,
    png: bool = True,
    services: Services | None = None,
    reviewer: Structured | None = llm.structured,
    inputs_dir: Path | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    rules: Rules = IRDAI,
) -> Run:
    """Run the graph until it finishes or pauses for a person; see `Run.resume`.

    The insurers are the in-process mock API under `scenario` unless a client is given.
    Output files go to runs/<id>/outputs; `png=False` skips the slow chart images.
    `reviewer=None` skips the LLM clinical review of letters; the Part C checklist still runs.
    Checkpoints go to runs/<id>/checkpoints.sqlite unless a checkpointer is given, so
    `reopen_run` can pick a paused run up again in another process.
    """
    run_id = run_id or new_run_id()
    run = _open_run(
        run_id=run_id,
        runs_dir=runs_dir,
        scenario=scenario,
        insurer=insurer,
        png=png,
        services=services,
        reviewer=reviewer,
        inputs_dir=inputs_dir,
        checkpointer=checkpointer,
        rules=rules,
    )
    initial = AgentState(run_id=run_id, user_query=user_query, task_plan=task_plan)
    run.result = run.graph.invoke(initial, run.config)
    return run


def reopen_run(
    run_id: str,
    *,
    runs_dir: Path | None = None,
    scenario: str = "main",
    insurer: InsurerClient | None = None,
    png: bool = True,
    services: Services | None = None,
    reviewer: Structured | None = llm.structured,
    inputs_dir: Path | None = None,
    rules: Rules = IRDAI,
) -> Run:
    """A run started earlier, rebuilt from its checkpoints with the services it ran with.

    The mock insurers live in this process, so they start afresh. That is safe at both
    pauses the graph has before filing: nothing reaches an insurer until approval.
    """
    run_dir = (runs_dir or get_settings().runs_dir) / run_id
    if not (run_dir / CHECKPOINTS).exists():
        raise FileNotFoundError(f"no checkpoints for run {run_id!r} in {run_dir}")
    run = _open_run(
        run_id=run_id,
        runs_dir=runs_dir,
        scenario=scenario,
        insurer=insurer,
        png=png,
        services=services,
        reviewer=reviewer,
        inputs_dir=inputs_dir,
        checkpointer=None,
        rules=rules,
    )
    run.result = {"__interrupt__": list(run.graph.get_state(run.config).interrupts)}
    return run


MAX_ANSWERS = 5
"""Answers `run_case` gives before giving up; the gate itself re-asks at most MAX_RETRIES."""


def run_case(
    *,
    approver: Approver | None = None,
    reviewer_answer: Approver | None = None,
    **kwargs: Any,
) -> tuple[AgentState, Path]:
    """Run the graph to the end. Returns the final state and the path of its trace.jsonl.

    At the approval gate `approver` answers for the person, and at human review
    `reviewer_answer` does; without one the run stays paused there, with nothing sent.
    Other arguments are `start_run`'s.
    """
    run = start_run(**kwargs)
    for _ in range(MAX_ANSWERS):
        if not run.pending:
            break
        ask = run.pending[0]
        answer = reviewer_answer if ask.get("kind") == "human_review" else approver
        if answer is None:
            break
        run.resume(answer(ask))
    return run.state, run.trace_path
