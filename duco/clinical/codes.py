"""Local code tables, candidate retrieval and the ICD-to-CPT crosswalk.

Codes are only ever chosen from these tables: retrieval narrows each finding or line item
to a few candidates, the LLM picks among them, and `duco.clinical.validate` checks the pick.
"""

import json
import re
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from duco.schemas import CodeSystem

DATA = Path(__file__).parent / "data"
_FILES = {
    CodeSystem.ICD10CM: "icd10cm.json",
    CodeSystem.WHO_ICD10: "who_icd10.json",
    CodeSystem.CPT: "cpt_subset.json",
}

Side = Literal["right", "left"]
_SIDES: tuple[Side, ...] = ("right", "left")


class CodeEntry(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    code: str
    title: str
    """Official title for ICD; a paraphrase for CPT."""
    billable: bool = True
    laterality: Literal["right", "left", "unspecified"] | None = None
    group: str | None = None
    """Codes in the same group describe one diagnosis or service; a claim uses at most one."""
    keywords: list[str] = Field(default_factory=list)
    who_equivalent: str | None = None
    secondary_only: bool = False
    requires_statement: str | None = None
    """Specificity the documents must state outright, e.g. "low complexity"."""
    unit_minutes: int | None = None
    """For time-based CPT codes: minutes per billed unit."""


class _Table(BaseModel):
    source: str
    codes: list[CodeEntry]


@cache
def table(system: CodeSystem) -> dict[str, CodeEntry]:
    data = _Table.model_validate_json((DATA / _FILES[system]).read_text())
    return {entry.code: entry for entry in data.codes}


def lookup(system: CodeSystem, code: str) -> CodeEntry | None:
    return table(system).get(code)


@cache
def _crosswalk() -> dict[str, frozenset[str]]:
    data = json.loads((DATA / "crosswalk.json").read_text())
    return {cpt: frozenset(codes) for cpt, codes in data["supports"].items()}


def supports(icd10cm: str, cpt: str) -> bool:
    """Whether the diagnosis justifies the procedure (secondary-only codes never do)."""
    return icd10cm in _crosswalk().get(cpt, frozenset())


def time_based_units(cpt: str, minutes: int) -> int | None:
    """Billed units for a session of `minutes`, e.g. 97110 at 45 minutes is 3 units."""
    entry = lookup(CodeSystem.CPT, cpt)
    if entry is None or entry.unit_minutes is None:
        return None
    return max(1, round(minutes / entry.unit_minutes))


def normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def stated_sides(text: str) -> set[Side]:
    """Sides the text states explicitly. Never inferred."""
    body = normalise(text)
    return {side for side in _SIDES if re.search(rf"\b{side}\b", body)}


def _matches(keyword: str, text: str) -> bool:
    return re.search(rf"(?<![\w-]){re.escape(keyword)}(?![\w-])", text) is not None


@dataclass(frozen=True)
class Candidate:
    entry: CodeEntry
    score: float
    matched: tuple[str, ...]


def retrieve(system: CodeSystem, text: str, k: int = 4) -> list[Candidate]:
    """Billable codes whose keywords appear in `text`, best first.

    Score: words of each matched keyword, then laterality. A code whose side the text
    states gains a point; one for the other side loses two; an unspecified-side code loses
    one when the text names a side (code what is stated, never less).
    """
    body = normalise(text)
    sides = stated_sides(body)
    candidates = []
    for entry in table(system).values():
        if not entry.billable:
            continue
        matched = tuple(kw for kw in entry.keywords if _matches(kw, body))
        if not matched:
            continue
        score = float(sum(len(kw.split()) for kw in matched))
        if entry.laterality in ("right", "left"):
            score += 1 if entry.laterality in sides else (-2 if sides else -0.5)
        elif entry.laterality == "unspecified":
            score += -1 if sides else 0.5
        candidates.append(Candidate(entry, score, matched))
    candidates.sort(key=lambda c: (-c.score, c.entry.code))
    return candidates[:k]
