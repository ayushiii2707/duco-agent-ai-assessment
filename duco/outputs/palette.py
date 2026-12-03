"""One colour per payer, shared by every visual so a payer looks the same everywhere.

Slots 1-3 of the validated categorical palette (colour-blind safe as a set). Two sit under
3:1 contrast on white, so every mark that uses them also carries a visible text label.
Colour follows the payer, never its rank: Plan A is blue whichever order it pays in.
"""

PAYER_SLOTS = ("#257de0", "#f47230")
"""Policies in policy_id order: the first policy is blue, the second orange."""
MEMBER = "#00b894"
"""What the family pays itself."""
NEUTRAL = "#9a9a9a"
"""Bills and amounts that come back later: context, not a payer."""
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"
SURFACE = "#ffffff"
FONT = "Inter, -apple-system, 'Segoe UI', Roboto, 'Noto Sans', sans-serif"


def payer_colours(policy_ids: list[str] | set[str]) -> dict[str, str]:
    ordered = sorted(policy_ids)
    if len(ordered) > len(PAYER_SLOTS):
        raise ValueError(f"only {len(PAYER_SLOTS)} payer colours; got {ordered}")
    return dict(zip(ordered, PAYER_SLOTS, strict=False))


def rgba(hex_colour: str, alpha: float) -> str:
    r, g, b = (int(hex_colour[i : i + 2], 16) for i in (1, 3, 5))
    return f"rgba({r},{g},{b},{alpha})"
