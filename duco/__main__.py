"""Command line: `python -m duco run` and `python -m duco resume <run_id>`."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from duco import __version__, runs, scenarios
from duco.graph.build import MAX_ANSWERS, Run, approve_all
from duco.insurers.faults import SCENARIOS
from duco.outputs.breakdown import render_summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="duco", description=__doc__)
    parser.add_argument("--version", action="version", version=f"duco {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="run the agent on the case and print the summary")
    run.add_argument("--query", default="", help="what the user is asking for")
    run.add_argument("--run-id", help="defaults to a timestamped id")
    run.add_argument("--runs-dir", type=Path, help="where runs/<id>/trace.jsonl is written")
    run.add_argument(
        "--scenario",
        default="main",
        choices=sorted(SCENARIOS),
        help="how the mock insurers behave, e.g. insurer_outage",
    )
    run.add_argument("--no-png", action="store_true", help="skip the chart images (faster)")
    run.add_argument(
        "--approve",
        action="store_true",
        help="approve the filing plan without asking (otherwise asked at a terminal)",
    )
    run.add_argument(
        "--replay",
        action="store_true",
        help="read and code with the recorded live replies: no API key, no network "
        "(the LLM clinical review of letters is skipped; the Part C checklist still runs)",
    )
    run.add_argument(
        "--variant",
        choices=scenarios.names(),
        help="a scenario variant from scenarios/ (replayed, offline): changed inputs, insurer "
        "behaviour or query",
    )
    resume = commands.add_parser("resume", help="answer a paused run and carry it on")
    resume.add_argument("run_id")
    resume.add_argument("--runs-dir", type=Path, help="where runs/<id>/ was written")
    answer = resume.add_mutually_exclusive_group()
    answer.add_argument("--approve", action="store_true", help="approve the filing plan")
    answer.add_argument(
        "--answer",
        type=json.loads,
        help='the answer as JSON, e.g. \'{"action": "stop"}\' at human review',
    )
    args = parser.parse_args(argv)

    if args.command == "resume":
        try:
            run = runs.resume(args.run_id, runs_dir=args.runs_dir)
        except FileNotFoundError as exc:
            print(exc, file=sys.stderr)
            return 1
        if not run.pending:
            print(f"Run {args.run_id} has finished; there is nothing to answer.")
            return 0
        if args.answer is not None:
            run.resume(args.answer)
    else:
        options = runs.RunOptions(
            query=args.query,
            scenario=args.scenario,
            variant=args.variant,
            replay=args.replay,
            png=not args.no_png,
        )
        run = runs.start(options, run_id=args.run_id, runs_dir=args.runs_dir)
    return _drive(run, auto=args.approve)


def _drive(run: Run, *, auto: bool) -> int:
    """Answer what can be answered here, then print where the run got to."""
    for _ in range(MAX_ANSWERS):
        if not run.pending:
            break
        answer = _answer(run.pending[0], auto=auto)
        if answer is None:
            break
        run.resume(answer)
    print(render_summary(run.state))
    run_id = run.config["configurable"]["thread_id"]
    if run.pending:
        _show(run.pending[0])
        if run.pending[0].get("kind") == "human_review":
            print(
                "\nWaiting for a person: nothing was settled or sent. Answer with\n"
                f'  python -m duco resume {run_id} --answer \'{{"action": "stop"}}\'\n'
                "or continue with corrections, e.g.\n"
                f"  python -m duco resume {run_id} --answer "
                '\'{"action": "continue", "corrections": '
                '{"<doc_id>": {"stated_total_paise": 3000000}}}\''
            )
        else:
            print(
                "\nWaiting for approval: nothing was sent. To send:\n"
                f"  python -m duco resume {run_id} --approve"
            )
    trace_path = run.trace_path
    print(f"\nTrace: {trace_path} ({len(trace_path.read_text().splitlines())} events)")
    return 0


def _answer(request: dict[str, Any], *, auto: bool) -> dict[str, Any] | None:
    """--approve answers the approval gate; a terminal asks; otherwise the run stays paused.

    Human review is never answered automatically: a person reads the values in doubt.
    """
    review = request.get("kind") == "human_review"
    if auto and not review:
        return approve_all(request)
    if not sys.stdin.isatty():
        return None
    _show(request)
    if review:
        return _review_answer(input(REVIEW_PROMPT).strip())
    reply = input("Approve and send? [y/N] ").strip().lower()
    return {"approved": reply in {"y", "yes"}, "approver": "person at the command line"}


REVIEW_PROMPT = (
    "\nType 'stop' to handle it yourself, 'continue' to retry, or a JSON answer such as\n"
    '{"action": "continue", "corrections": {"pt_invoice": {"stated_total_paise": 3000000}}}\n> '
)


def _review_answer(reply: str) -> Any:
    """'stop' and 'continue' are shorthands; anything else is passed on as JSON or text, and
    the node asks again if it can't use it."""
    if reply.lower() in {"stop", "continue"}:
        return {"action": reply.lower(), "reviewer": "person at the command line"}
    try:
        answer = json.loads(reply)
    except json.JSONDecodeError:
        return reply
    if isinstance(answer, dict):
        answer.setdefault("reviewer", "person at the command line")
    return answer


def _show(request: dict[str, Any]) -> None:
    if request.get("kind") == "human_review":
        _show_review(request)
        return
    print(f"\n{request['question']}")
    for n, s in enumerate(request["submissions"], start=1):
        print(
            f"  {n}. {s['claim_id']} → {s['policy_id']} ({s['use']}, {s['position']} payer): "
            f"engine expects {s['expected_paid']}; attach {', '.join(s['attachments'])}"
        )
    for letter in request["letters"]:
        if letter["open_items"]:
            open_items = ", ".join(letter["open_items"])
            print(f"  Letter to {letter['policy_id']} has open items: {open_items}")


def _show_review(request: dict[str, Any]) -> None:
    print(f"\n{request['question']} (escalated from {request['escalated_from']})")
    for issue in request["issues"]:
        print(f"  - {issue['message']}")
    for doc in request["documents"]:
        print(f"  {doc['doc_id']}:")
        for value in doc["in_doubt"]:
            print(
                f"    {value['field']} = {value['shown_as']}  "
                f'(read from: "{value["evidence_quote"]}", confidence {value["confidence"]})'
            )
        for item in doc["line_items"]:
            print(f"    line: {item['description']}: {item['amount']}")


if __name__ == "__main__":
    raise SystemExit(main())
