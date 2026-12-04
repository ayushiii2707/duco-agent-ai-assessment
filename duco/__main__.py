"""Command line: `python -m duco run`."""

import argparse
from pathlib import Path

from duco.graph.build import run_case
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
    args = parser.parse_args(argv)

    state, trace_path = run_case(
        user_query=args.query,
        run_id=args.run_id,
        runs_dir=args.runs_dir,
        scenario=args.scenario,
        png=not args.no_png,
    )
    print(render_summary(state))
    print(f"\nTrace: {trace_path} ({len(trace_path.read_text().splitlines())} events)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
