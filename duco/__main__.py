"""Command line: `python -m duco run`."""

import argparse
import sys
from pathlib import Path
from typing import Any

from duco import scenarios
from duco.graph import replay
from duco.graph.build import MAX_ANSWERS, approve_all, start_run
from duco.insurers.faults import SCENARIOS
from duco.outputs.breakdown import render_summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="duco", description=__doc__)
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
    args = parser.parse_args(argv)

    options = {"scenario": args.scenario}
    if args.replay:
        options |= {"services": replay.services(), "reviewer": None}
    if args.variant:
        options |= scenarios.run_kwargs(scenarios.load(args.variant))
    run = start_run(
        user_query=args.query,
        run_id=args.run_id,
        runs_dir=args.runs_dir,
        png=not args.no_png,
        **options,
    )
    for _ in range(MAX_ANSWERS):
        if not run.pending:
            break
        answer = _answer(run.pending[0], auto=args.approve)
        if answer is None:
            break
        run.resume(answer)
    print(render_summary(run.state))
    if run.pending:
        _show(run.pending[0])
        print("\nWaiting for approval: nothing was sent. Run again with --approve to send.")
    trace_path = run.trace_path
    print(f"\nTrace: {trace_path} ({len(trace_path.read_text().splitlines())} events)")
    return 0


def _answer(request: dict[str, Any], *, auto: bool) -> dict[str, Any] | None:
    """--approve answers yes; a terminal asks; anything else leaves the run paused."""
    if auto:
        return approve_all(request)
    if not sys.stdin.isatty():
        return None
    _show(request)
    reply = input("Approve and send? [y/N] ").strip().lower()
    return {"approved": reply in {"y", "yes"}, "approver": "person at the command line"}


def _show(request: dict[str, Any]) -> None:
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


if __name__ == "__main__":
    raise SystemExit(main())
