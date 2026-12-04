"""Bill-image reading: a field-guided Hunter pass, a free-scan Mapper pass and code checks.

1. `preprocess.prepare` flattens a photographed page, deskews it and caps its size.
2. Hunter: `structured()` reads the named fields, the line items and the stated total.
3. Mapper: a second `structured()` call transcribes every label and every priced table cell
   without being told what matters. It is the independent reading the Hunter is compared to.
4. Code turns amounts into paise and checks them: lines sum to the total, the amount in
   words equals the total, the session count matches the session log, printed weekdays match
   their dates, and on the estimate both passes chose the same hand-marked bed category.
   Arithmetic and agreement set confidence, never the model's own rating.
"""

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path

from duco import llm
from duco.cob.money import format_inr
from duco.config import REPO_ROOT, get_settings
from duco.graph.trace import note
from duco.perception import preprocess
from duco.perception.reconcile import CORROBORATED, UNVERIFIED, confidence, issue, mentions
from duco.schemas import (
    DocumentExtraction,
    DocumentKind,
    DocumentReading,
    Extracted,
    ExtractedLineItem,
    QuotedField,
    QuotedLineItem,
    SourceDocument,
    TraceEvent,
    TraceEventType,
    ValidationIssue,
)

_QUOTE_RULES = """\
Every evidence_quote is the text as it appears on the page, one contiguous span, including
handwriting. Copy amounts and dates exactly as written, digits and separators included; do not
convert, total or reformat anything. If a value is not on the page, leave it out.
Leave findings empty.
"""
HUNTER_SYSTEM = {
    DocumentKind.PT_INVOICE: """\
You read an Indian physiotherapy invoice for a health-insurance claim.
fields: use exactly these names when the page states them: patient_name, provider_name,
invoice_number, invoice_date, diagnosis, treating_physiotherapist, amount_in_words,
session_log. session_log is every numbered entry of the session log, each as printed
(weekday and date), joined with "; ".
line_items: one per billed line, with quantity_text from the Qty column, amount_text from the
Amount column and dates_text from the line's "Date(s)" note.
total_text: the invoice TOTAL.
"""
    + _QUOTE_RULES,
    DocumentKind.SURGEON_ESTIMATE: """\
You read an Indian hospital bill estimate for a planned surgery.
The estimate prices several bed categories side by side. The patient's choice is marked by
hand (ringed, ticked or bracketed). Read only that marked column.
fields: use exactly these names when the page states them: patient_name, provider_name,
treating_doctor, diagnosis, procedure, planned_date, length_of_stay, room_category,
room_rent_per_day, amount_in_words. planned_date is the date of admission as written,
including any weekday. room_category is the marked bed category's header and
room_rent_per_day its bed charge.
line_items: one per priced procedure row, amounts from the marked column only. Skip the bed
charge, ward, inclusion, "as per actual" and total rows.
total_text: the marked column's total.
"""
    + _QUOTE_RULES,
}
MAPPER_SYSTEM = """\
You transcribe a document image for a second, independent check. Do not interpret it.
fields: one per labelled value on the page, printed or handwritten; name is the label as
printed, in lower case. Text without a label is transcribed too, each as one field:
- letterhead: the issuer's name exactly as printed at the top of the page;
- every handwritten note or annotation, named "handwritten note N" (N from 1);
- every list under a heading (for example a log of dates), named by the heading, with the
  whole list copied in order as the value.
If any table column is circled, ringed, ticked or bracketed by hand, add a field named
marked_column whose value is that column's header as printed.
line_items: one per table cell that holds an amount, including totals and rates. When a table
prices several columns, description is "<row label> | <column header>"; otherwise it is the
row's description. amount_text is the amount exactly as printed.
total_text: the document's total if it states exactly one, else null.
"""
MAPPER_PROMPT = (
    "Transcribe every label, value, unlabelled block of text and priced table cell on this page."
)

REQUIRED = {
    DocumentKind.PT_INVOICE: ("patient_name", "provider_name", "invoice_date", "session_log"),
    DocumentKind.SURGEON_ESTIMATE: (
        "patient_name",
        "provider_name",
        "planned_date",
        "room_category",
        "room_rent_per_day",
    ),
}
AMOUNT_FIELDS = ("room_rent_per_day",)
DATE_FIELDS = ("invoice_date", "planned_date")

Structured = Callable[..., DocumentReading]

_CURRENCY = re.compile(r"₹|\brs\.?|\binr\b|/-|per\s+day|only|\s", re.IGNORECASE)
_AMOUNT = re.compile(r"(\d[\d,]*)(?:\.(\d{1,2}))?")
_DATE = re.compile(r"(?<!\d)(\d{1,2})[/.-](\d{1,2})[/.-](\d{4}|\d{2})(?!\d)")
_WEEKDAY = re.compile(r"\b(mon|tue|wed|thu|fri|sat|sun)[a-z]*\b", re.IGNORECASE)
_WEEKDAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")

_ONES = {
    w: n
    for n, w in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen "  # noqa: SIM905
        "fourteen fifteen sixteen seventeen eighteen nineteen".split()
    )
}
_TENS = {
    w: 10 * n
    for n, w in enumerate(
        ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")
    )
    if w
}
_SCALES = {"thousand": 1_000, "lakh": 1_00_000, "lakhs": 1_00_000, "lac": 1_00_000}
_SCALES |= {"lacs": 1_00_000, "crore": 1_00_00_000, "crores": 1_00_00_000}
_FILLER = {"rupees", "rupee", "rs", "inr", "only", "and", "sum", "of"}


@dataclass
class ReadResult:
    extraction: DocumentExtraction
    issues: list[ValidationIssue] = field(default_factory=list)
    """Errors retry the reading with their hint; warnings go to human review."""
    trace: list[TraceEvent] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Parsers: printed text to paise, dates and counts. None means "could not read".
# ---------------------------------------------------------------------------


def parse_paise(text: str | None) -> int | None:
    """Rupees as printed ("₹3,50,000", "2500/- per day", "30,000.00") to integer paise."""
    if not text:
        return None
    match = _AMOUNT.fullmatch(_CURRENCY.sub("", text))
    if not match or match.group(1).endswith(","):
        return None
    try:
        rupees = Decimal(match.group(1).replace(",", "") + "." + (match.group(2) or "0"))
    except InvalidOperation:
        return None
    return int(rupees * 100)


def words_to_paise(text: str | None) -> int | None:
    """Indian-English amount in words ("Rs. Four Lakh Fifty Thousand only") to paise.

    Words before the first number word are skipped; an unknown word after it is a misread.
    """
    if not text:
        return None
    words = re.sub(r"[^a-z ]", " ", text.casefold().replace("-", " ")).split()
    total = current = 0
    seen = False
    for word in words:
        if word in _FILLER:
            continue
        number_word = word in _ONES or word in _TENS or word in _SCALES or word == "hundred"
        if not seen and not number_word:
            continue  # a lead-in such as "Twin opted -" before the amount
        if word in _ONES:
            current += _ONES[word]
        elif word in _TENS:
            current += _TENS[word]
        elif word == "hundred":
            current = (current or 1) * 100
        elif word in _SCALES:
            total += (current or 1) * _SCALES[word]
            current = 0
        else:
            return None
        seen = True
    return (total + current) * 100 if seen else None


def parse_dates(text: str | None) -> list[date]:
    """Every day-first date in `text` ("15/12/26", "05/10/2026"); invalid ones are skipped."""
    found = []
    for day, month, year in _DATE.findall(text or ""):
        full_year = int(year) + 2000 if len(year) == 2 else int(year)
        try:
            found.append(date(full_year, int(month), int(day)))
        except ValueError:
            continue
    return found


def weekday_mismatches(text: str) -> list[str]:
    """Entries ("Mon 05/10/2026", "15/12/26 (Tue)") whose printed weekday is not the date's."""
    bad = []
    for entry in re.split(r"[;\n]", text):
        dates, days = parse_dates(entry), _WEEKDAY.findall(entry)
        if (
            len(dates) == 1
            and len(days) == 1
            and _WEEKDAYS.index(days[0][:3].casefold()) != dates[0].weekday()
        ):
            bad.append(entry.strip())
    return bad


def parse_count(text: str | None) -> int | None:
    match = re.fullmatch(r"\s*(\d+)\s*", text or "")
    return int(match.group(1)) if match else None


# ---------------------------------------------------------------------------
# The Mapper's transcription as something to check the Hunter against.
# ---------------------------------------------------------------------------


@dataclass
class Transcript:
    fields: list[QuotedField]
    cells: list[QuotedLineItem]
    total_text: str | None

    @classmethod
    def of(cls, reading: DocumentReading) -> "Transcript":
        return cls(reading.fields, reading.line_items, reading.total_text)

    @property
    def marked_column(self) -> str | None:
        return next((f.value for f in self.fields if _key(f.name) == "marked_column"), None)

    def texts(self) -> Iterable[str]:
        for f in self.fields:
            yield from (f.value, f.evidence_quote)
        for cell in self.cells:
            yield from (cell.description, cell.amount_text, cell.evidence_quote)
            yield from (cell.dates_text or "", cell.quantity_text or "")

    def amounts(self, column: str | None = None) -> set[int]:
        """Paise of every transcribed cell, or only the cells of one table column."""
        found = {
            paise
            for cell in self.cells
            if column is None or mentions(cell.description, column)
            if (paise := parse_paise(cell.amount_text)) is not None
        }
        if column is None and (total := parse_paise(self.total_text)) is not None:
            found.add(total)
        return found

    def supports(self, value: str) -> bool:
        """The value appears in the transcription as words, as a date, or as an amount."""
        if any(mentions(text, value) for text in self.texts()):
            return True
        if dates := parse_dates(value):
            return any(set(dates) <= set(parse_dates(text)) for text in self.texts())
        paise = parse_paise(value)
        return paise is not None and paise in self.amounts()


def _key(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.casefold()).strip("_")


# ---------------------------------------------------------------------------
# The reader
# ---------------------------------------------------------------------------


def _hunter_prompt(hints: Iterable[str]) -> str:
    prompt = "Read this document."
    if hints := [h for h in hints if h]:
        prompt += " An earlier reading failed these checks; fix them:\n- " + "\n- ".join(hints)
    return prompt


def read_image(
    doc: SourceDocument,
    *,
    hints: Iterable[str] = (),
    root: Path = REPO_ROOT,
    prepared_dir: Path | None = None,
    structured: Structured = llm.structured,
) -> ReadResult:
    """Read a bill image twice and check the readings; see the module docstring.

    `hints` come from a failed earlier attempt's issues and go to the Hunter only, so the
    Mapper stays an independent reading (and is served from the cache on a retry).
    """
    if doc.kind not in HUNTER_SYSTEM:
        raise ValueError(f"{doc.doc_id}: no image reader for {doc.kind}")
    prepared = preprocess.prepare(
        root / doc.path, prepared_dir or get_settings().runs_dir / "prepared"
    )
    image = llm.image_block(prepared.path)
    hunter = structured(
        system=HUNTER_SYSTEM[doc.kind],
        content=[image, llm.text_block(_hunter_prompt(hints))],
        schema=DocumentReading,
    )
    mapper = Transcript.of(
        structured(
            system=MAPPER_SYSTEM,
            content=[image, llm.text_block(MAPPER_PROMPT)],
            schema=DocumentReading,
        )
    )
    trace = [
        note(
            TraceEventType.TOOL_CALL,
            f"prepared {doc.doc_id} for reading",
            flattened=prepared.flattened,
            skew_degrees=prepared.skew_degrees,
            scale=prepared.scale,
            size=[prepared.width, prepared.height],
        ),
        note(
            TraceEventType.TOOL_CALL,
            f"Hunter pass over {doc.doc_id}",
            fields=[f.name for f in hunter.fields],
            line_items=len(hunter.line_items),
            hints=list(hints),
        ),
        note(
            TraceEventType.TOOL_CALL,
            f"Mapper pass over {doc.doc_id}",
            fields=len(mapper.fields),
            cells=len(mapper.cells),
            marked_column=mapper.marked_column,
        ),
    ]
    checker = _Checker(doc, hunter, mapper)
    result = checker.run()
    trace.append(
        note(
            TraceEventType.DECISION,
            checker.verdict(),
            passes_agree=result.passes_agree,
            arithmetic_ok=result.arithmetic_ok,
            confidence=result.confidence,
            issues=[i.message for i in checker.issues],
        )
    )
    return ReadResult(result, checker.issues, trace)


class _Checker:
    """Turns two readings into a `DocumentExtraction` plus the issues that block it."""

    def __init__(self, doc: SourceDocument, hunter: DocumentReading, mapper: Transcript):
        self.doc, self.hunter, self.mapper = doc, hunter, mapper
        self.issues: list[ValidationIssue] = []
        self.raw = {_key(f.name): f for f in hunter.fields}
        self.column = self.raw["room_category"].value if "room_category" in self.raw else None

    def error(self, check: str, message: str, hint: str) -> None:
        self.issues.append(issue(check, f"{self.doc.doc_id}: {message}", hint))

    def warn(self, check: str, message: str) -> None:
        self.issues.append(issue(check, f"{self.doc.doc_id}: {message}", warning=True))

    def extracted(self, typ: type, value: object, quote: str, score: float) -> Extracted:
        return Extracted[typ](  # type: ignore[valid-type]
            value=value, evidence_quote=quote, source=self.doc.doc_id, confidence=score
        )

    def run(self) -> DocumentExtraction:
        fields = self._fields()
        lines = self._line_items()
        total = self._total()
        arithmetic_ok = self._arithmetic(lines, total)
        words_ok = self._words(total)
        self._kind_checks(lines)

        scores = [f.confidence for f in fields.values()]
        scores += [li.amount_paise.confidence for li in lines]
        scores += [total.confidence] if total else [UNVERIFIED]
        money_agrees = all(li.amount_paise.confidence == CORROBORATED for li in lines) and bool(
            total and total.confidence == CORROBORATED
        )
        blocked = not (arithmetic_ok and words_ok) or any(i.retryable for i in self.issues)
        return DocumentExtraction(
            doc_id=self.doc.doc_id,
            kind=self.doc.kind,
            fields=fields,
            line_items=lines,
            stated_total_paise=total,
            passes_agree=bool(lines)
            and money_agrees
            and not any(i.check == "passes_disagree" for i in self.issues),
            arithmetic_ok=arithmetic_ok,
            confidence=UNVERIFIED if blocked else min(scores, default=UNVERIFIED),
        )

    def verdict(self) -> str:
        errors = sum(i.retryable for i in self.issues)
        if errors:
            return f"{self.doc.doc_id} reading: {errors} error(s), retry"
        if self.issues:
            return f"{self.doc.doc_id} reading checks out; {len(self.issues)} warning(s) for review"
        return f"{self.doc.doc_id} reading verified by both passes and arithmetic"

    # -- fields ------------------------------------------------------------

    def _fields(self) -> dict[str, Extracted[str]]:
        fields = {}
        for name, item in self.raw.items():
            readable = True
            if name in DATE_FIELDS and not parse_dates(item.value):
                readable = False
                self.error("date", f"{name} '{item.value}' is not a date", f"re-read {name}")
            if name in AMOUNT_FIELDS and parse_paise(item.value) is None:
                readable = False
                self.error("amount", f"{name} '{item.value}' is not an amount", f"re-read {name}")
            agreed = self._corroborated(name, item.value)
            if readable and not agreed and name != "room_category":
                self.warn("passes_disagree", f"the Mapper pass did not see {name} '{item.value}'")
            fields[name] = self.extracted(
                str, item.value, item.evidence_quote, confidence(readable, agreed)
            )
        for name in REQUIRED[self.doc.kind]:
            if name not in fields:
                self.error("required_field", f"{name} missing", f"read {name} from the page")
        return fields

    def _corroborated(self, name: str, value: str) -> bool:
        if name == "room_category":
            return self._column_agrees()
        if name == "room_rent_per_day" and self.column:
            return parse_paise(value) in self.mapper.amounts(self.column)
        if name == "session_log":
            return set(parse_dates(value)) <= {
                d for text in self.mapper.texts() for d in parse_dates(text)
            }
        return self.mapper.supports(value)

    def _column_agrees(self) -> bool:
        """Both passes picked the same hand-marked column: a wrong one changes the money."""
        marked = self.mapper.marked_column
        if (
            marked
            and self.column
            and (mentions(marked, self.column) or mentions(self.column, marked))
        ):
            return True
        self.error(
            "marked_column",
            f"the Hunter read the '{self.column}' column but the Mapper saw "
            f"'{marked or 'no'}' column marked by hand",
            "find the bed category that is ringed or ticked by hand and read only that column",
        )
        return False

    # -- money -------------------------------------------------------------

    def _line_items(self) -> list[ExtractedLineItem]:
        if not self.hunter.line_items:
            self.error("line_items", "no line items read", "read every billed line")
        column_cells = self.mapper.amounts(self.column) if self.column else self.mapper.amounts()
        lines = []
        for item in self.hunter.line_items:
            paise = parse_paise(item.amount_text)
            if paise is None:
                self.error(
                    "amount",
                    f"'{item.amount_text}' for '{item.description}' is not an amount",
                    "copy the amount exactly as printed",
                )
            agreed = paise is not None and paise in column_cells
            if paise is not None and not agreed:
                self.warn(
                    "passes_disagree",
                    f"the Mapper pass did not see {_inr(paise)} for '{item.description}'",
                )
            score = confidence(paise is not None, agreed)
            units = parse_count(item.quantity_text)
            dates = parse_dates(item.dates_text)
            lines.append(
                ExtractedLineItem(
                    description=self.extracted(str, item.description, item.evidence_quote, score),
                    amount_paise=self.extracted(int, paise, item.amount_text, score),
                    units=self.extracted(int, units, item.quantity_text or "", score)
                    if units is not None
                    else None,
                    dates_of_service=self.extracted(list[date], dates, item.dates_text or "", score)
                    if dates
                    else None,
                )
            )
        return lines

    def _total(self) -> Extracted[int] | None:
        paise = parse_paise(self.hunter.total_text)
        if paise is None:
            self.error(
                "total",
                f"total '{self.hunter.total_text}' is not an amount",
                "copy the stated total exactly as printed",
            )
            return None
        cells = self.mapper.amounts(self.column) if self.column else self.mapper.amounts()
        agreed = paise in cells
        if not agreed:
            self.warn("passes_disagree", f"the Mapper pass did not see the total {_inr(paise)}")
        return self.extracted(int, paise, self.hunter.total_text or "", confidence(True, agreed))

    def _arithmetic(self, lines: list[ExtractedLineItem], total: Extracted[int] | None) -> bool:
        amounts = [li.amount_paise.value for li in lines]
        if total is None or total.value is None or None in amounts or not amounts:
            return False
        summed = sum(a for a in amounts if a is not None)
        if summed != total.value:
            self.error(
                "arithmetic",
                f"line items sum to {_inr(summed)} but the total reads {_inr(total.value)}",
                "re-read each line amount and the total digit by digit",
            )
            return False
        return True

    def _words(self, total: Extracted[int] | None) -> bool:
        words = self.raw.get("amount_in_words")
        if words is None:
            self.warn("amount_in_words", "no amount in words to confirm the total")
            return True
        paise = words_to_paise(words.value)
        if paise is None:
            self.error(
                "amount_in_words",
                f"amount in words '{words.value}' could not be read as a number",
                "copy the amount in words exactly as written",
            )
            return False
        if total is not None and total.value is not None and paise != total.value:
            self.error(
                "amount_in_words",
                f"the amount in words says {_inr(paise)} but the total reads {_inr(total.value)}",
                "the words and the figure must be read from the same marked column",
            )
            return False
        return True

    # -- document-specific consistency --------------------------------------

    def _kind_checks(self, lines: list[ExtractedLineItem]) -> None:
        for name in ("planned_date", "session_log"):
            if name in self.raw and (bad := weekday_mismatches(self.raw[name].value)):
                self.error(
                    "weekday",
                    f"{name}: printed weekday does not match the date in {bad}",
                    f"re-read the digits of {name}; the weekday printed beside it is right",
                )
        if self.doc.kind is DocumentKind.PT_INVOICE and "session_log" in self.raw:
            logged = parse_dates(self.raw["session_log"].value)
            if len(set(logged)) != len(logged):
                self.error("session_log", "the session log repeats a date", "re-read the log")
            counted = [li for li in lines if li.units and (li.units.value or 0) > 1]
            for line in counted:
                if line.units and line.units.value != len(logged):
                    self.error(
                        "session_count",
                        f"'{line.description.value}' bills {line.units.value} sessions but the "
                        f"log lists {len(logged)}",
                        "count the session log entries and re-read the Qty column",
                    )
                elif line.dates_of_service is not None:
                    line.dates_of_service = self.extracted(
                        list[date],
                        sorted(logged),
                        self.raw["session_log"].evidence_quote,
                        line.units.confidence,
                    )


def _inr(paise: int) -> str:
    return format_inr(paise)
