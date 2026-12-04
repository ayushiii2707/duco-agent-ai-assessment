"""Render the committed fallback MP3s for the audio briefing from the fixture state.

    uv run python scripts/render_briefing_audio.py [--today 2026-12-04]

Calls edge-tts (Microsoft's online voices, no API key) once per language. The case is
fictional mock data. Each MP3 gets a JSON sidecar holding the sha256 of the text it says;
the agent plays a committed MP3 only when that hash matches the script it just composed.
No LLM is called.
"""

import argparse
import json
from datetime import date

from duco.config import REPO_ROOT
from duco.graph.nodes import stubs
from duco.outputs.audio import (
    MAX_SECONDS,
    PRERENDERED,
    VOICES,
    briefing_facts,
    compose,
    edge_synthesise,
    sidecar,
)
from duco.schemas import AgentState, ClaimCase, Person


def fixture_state() -> AgentState:
    data = json.loads((REPO_ROOT / "tests" / "fixtures" / "extracted_cases.json").read_text())
    state = AgentState(
        run_id="briefing-audio",
        people=[Person.model_validate(p) for p in data["people"]],
        cases=[ClaimCase.model_validate(c) for c in data["cases"]],
    )
    state = state.model_copy(update={"coverage": stubs.fetch_coverage(state)["coverage"]})
    found = stubs.adjudicate(state)
    return state.model_copy(
        update={"strategies": found["strategies"], "recommendation": found["recommendation"]}
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--today", type=date.fromisoformat, default=date.today())
    args = parser.parse_args()

    composed = compose(briefing_facts(fixture_state(), today=args.today))
    if composed.issues:
        raise SystemExit(
            "the script did not pass its gate:\n" + "\n".join(i.message for i in composed.issues)
        )
    PRERENDERED.mkdir(parents=True, exist_ok=True)
    for language, result in composed.scripts.items():
        b = result.briefing
        data = edge_synthesise(b.spoken, VOICES[language])
        (PRERENDERED / f"briefing_{language}.mp3").write_bytes(data)
        meta = sidecar(b, data)
        (PRERENDERED / f"briefing_{language}.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        flag = "" if meta["seconds"] <= MAX_SECONDS else f"  OVER {MAX_SECONDS:.0f} s"
        print(f"{language}: {meta['seconds']} s, level {b.level}{flag}")


if __name__ == "__main__":
    main()
