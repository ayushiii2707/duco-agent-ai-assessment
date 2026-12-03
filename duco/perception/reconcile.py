"""Two-pass agreement and quote checks that set extraction confidence.

Model self-ratings are not used. Confidence comes from whether a quote really appears in the
document and whether an independent second reading found the same text.
"""

import re

from duco.schemas import Severity, ValidationIssue

NODE = "verify_extraction"
VERIFIED, CORROBORATED, UNVERIFIED = 0.6, 1.0, 0.0
MIN_OVERLAP_WORDS = 3
"""A shorter passage than this ("right knee") sits inside too many unrelated sentences."""
_PUNCT = str.maketrans(
    {"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": "-"}
)


def normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text.translate(_PUNCT)).strip().casefold()


def find_page(quote: str, pages: list[str]) -> int | None:
    """1-based page holding `quote`, or None if it appears nowhere (or is empty)."""
    needle = normalise(quote)
    if not needle:
        return None
    return next((i for i, page in enumerate(pages, start=1) if needle in normalise(page)), None)


def overlaps(a: str, b: str) -> bool:
    """One passage contains the other, ignoring case, spacing and typographic punctuation.

    The contained passage must be at least `MIN_OVERLAP_WORDS` words long.
    """
    a, b = normalise(a), normalise(b)
    short, long = sorted((a, b), key=len)
    return len(short.split()) >= MIN_OVERLAP_WORDS and short in long


def mentions(text: str, value: str) -> bool:
    """`value` appears in `text` as whole words, ignoring case, spacing and punctuation style."""
    needle = normalise(value)
    return (
        bool(needle)
        and re.search(rf"(?<!\w){re.escape(needle)}(?!\w)", normalise(text)) is not None
    )


def confidence(found: bool, corroborated: bool) -> float:
    if not found:
        return UNVERIFIED
    return CORROBORATED if corroborated else VERIFIED


def issue(check: str, message: str, hint: str = "", *, warning: bool = False) -> ValidationIssue:
    return ValidationIssue(
        node=NODE,
        check=check,
        message=message,
        hint=hint,
        severity=Severity.WARNING if warning else Severity.ERROR,
        retryable=not warning,
    )
