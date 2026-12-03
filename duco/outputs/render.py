"""Write the visual outputs for one run: breakdown page, cost-flow Sankey, 'you pay' bar.

HTML is always written (self-contained, works offline). PNG needs Kaleido's headless
Chrome; where it is missing the PNG is skipped and the reason returned for the trace.
"""

from collections.abc import Callable
from pathlib import Path

import plotly.graph_objects as go

from duco.config import REPO_ROOT
from duco.outputs.breakdown import render_breakdown_html
from duco.outputs.sankey import chosen_strategy, sankey_figure, you_pay_figure
from duco.schemas import AgentState, OutputArtifact

FIGURES: dict[str, tuple[str, Callable[[AgentState, str | None], go.Figure], str]] = {
    "sankey": ("cost_flow", sankey_figure, "Where each rupee of the bills goes"),
    "you_pay_bar": ("you_pay", you_pay_figure, "What the family pays now and in the end"),
}


def _shown(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def render_outputs(
    state: AgentState, out_dir: Path, *, strategy_id: str | None = None, png: bool = True
) -> tuple[list[OutputArtifact], list[str]]:
    """Write every visual for the strategy (default: the recommended one).

    Returns the artifacts and notes on anything skipped, for the run trace.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    strategy = chosen_strategy(state, strategy_id).strategy_id
    artifacts, notes = [], []

    page = out_dir / "breakdown.html"
    page.write_text(render_breakdown_html(state), encoding="utf-8")
    artifacts.append(
        OutputArtifact(kind="breakdown", path=_shown(page), description="Who pays what, per claim")
    )
    for kind, (stem, build, description) in FIGURES.items():
        fig = build(state, strategy)
        html = out_dir / f"{stem}.html"
        fig.write_html(html, include_plotlyjs=True, full_html=True)
        artifacts.append(OutputArtifact(kind=kind, path=_shown(html), description=description))
        if not png:
            continue
        image = out_dir / f"{stem}.png"
        try:
            fig.write_image(image, scale=2)
        except Exception as exc:  # Kaleido raises several types when Chrome is missing
            notes.append(f"{stem}.png skipped: {type(exc).__name__}: {exc}"[:200])
        else:
            artifacts.append(
                OutputArtifact(kind=kind, path=_shown(image), description=f"{description} (PNG)")
            )
    return artifacts, notes
