"""The registry of regulatory statements outputs may use, parsed from `regulations.md`.

Outputs state a regulation only through `cite()`, so every sentence about the law traces
back to a recorded source and clause. `forbidden_citations()` finds text that cites repealed
or foreign rules as if they bound Indian insurers.
"""

import re
from dataclasses import dataclass
from functools import cache
from pathlib import Path

REGISTRY = Path(__file__).with_name("regulations.md")
_FIELD = re.compile(r"^- \*\*(\w+):\*\* (.+)$")


@dataclass(frozen=True)
class Regulation:
    id: str
    topic: str
    source: str
    clause: str
    url: str
    kind: str
    """"quote" (verbatim) or "paraphrase"."""
    text: str

    @property
    def short_source(self) -> str:
        """The source without its circular number, e.g. "IRDAI Master Circular … 29.05.2024"."""
        name, *rest = self.source.split(", ")
        return f"{name}, {rest[-1]}" if rest else name

    def citation(self) -> str:
        return f"{self.short_source}, {self.clause}"

    def render(self) -> str:
        """The statement as an output prints it: quoted or paraphrased, then its citation."""
        if self.kind == "quote":
            return f"“{self.text}” ({self.citation()})"
        return f"{self.text} ({self.citation()})"


@dataclass(frozen=True)
class Registry:
    entries: dict[str, Regulation]
    forbidden: tuple[re.Pattern[str], ...]


def parse(text: str) -> Registry:
    body, _, never = text.partition("# Never cite as current law")
    entries = {}
    for block in re.split(r"^## ", body, flags=re.M)[1:]:
        reg_id, _, rest = block.partition("\n")
        fields = {
            m.group(1).lower(): m.group(2).strip()
            for m in map(_FIELD.match, rest.splitlines())
            if m
        }
        quote = " ".join(line[2:].strip() for line in rest.splitlines() if line.startswith("> "))
        missing = {"topic", "source", "clause", "url", "kind"} - fields.keys()
        if missing or not quote or fields.get("kind") not in {"quote", "paraphrase"}:
            raise ValueError(f"regulation {reg_id.strip()}: malformed entry ({sorted(missing)})")
        entries[reg_id.strip()] = Regulation(
            id=reg_id.strip(),
            topic=fields["topic"],
            source=fields["source"],
            clause=fields["clause"],
            url=fields["url"],
            kind=fields["kind"],
            text=quote,
        )
    patterns = tuple(
        re.compile(line[2:].strip(), re.IGNORECASE)
        for line in never.splitlines()
        if line.startswith("- ")
    )
    return Registry(entries, patterns)


@cache
def registry() -> Registry:
    return parse(REGISTRY.read_text(encoding="utf-8"))


def cite(reg_id: str) -> str:
    """Render a recorded statement; an unknown id is a bug, so it raises."""
    try:
        return registry().entries[reg_id].render()
    except KeyError:
        raise KeyError(f"no regulation {reg_id!r} in {REGISTRY.name}") from None


def cited_ids(text: str) -> list[str]:
    """Registry entries whose rendered statement appears in `text`."""
    return [r.id for r in registry().entries.values() if r.render() in text]


def forbidden_citations(text: str) -> list[str]:
    """Repealed or foreign rules cited in `text` outside the recorded repeal statement."""
    cleaned = text
    for reg in registry().entries.values():
        cleaned = cleaned.replace(reg.render(), "")
    return [p.pattern for p in registry().forbidden if p.search(cleaned)]


def uncited_quotes(text: str) -> list[str]:
    """Quoted spans next to a regulator's name that are not a recorded quote."""
    recorded = {r.text for r in registry().entries.values() if r.kind == "quote"}
    found = []
    for match in re.finditer(r"“([^”]+)”\s*\(([^)]*)\)", text):
        quote, source = match.groups()
        if re.search(r"IRDAI|Circular|Regulation", source) and quote not in recorded:
            found.append(quote)
    return found
