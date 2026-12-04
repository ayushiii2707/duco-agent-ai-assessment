"""Audio briefing: a plain-language script from validated numbers, a readability gate, TTS.

The script is assembled from sentence templates. Every amount comes from the engine's
adjudications (integer paise) and every deadline from the settlement steps or the policy
schedules, so no model can mishear or round a number. The English gate measures what the
listener hears: amounts are spelled out ("four lakh fifty thousand rupees") before
Flesch-Kincaid and SMOG are taken. textstat has no Hindi formula, so the Hindi script is
checked for sentence length, duration and that it states exactly the English amounts.
"""

import asyncio
import hashlib
import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

import textstat

from duco.cob.money import format_inr
from duco.config import REPO_ROOT, get_settings
from duco.graph.trace import note
from duco.outputs.sankey import chosen_strategy, plan_label
from duco.schemas import (
    AgentState,
    CareSetting,
    OutputArtifact,
    Severity,
    TraceEvent,
    TraceEventType,
    ValidationIssue,
)

NODE = "render_outputs"
LANGUAGES = ("en", "hi")
GRADE_RANGE = (6.0, 8.0)
MAX_SECONDS = 90.0
MAX_SENTENCE_WORDS = 28
WORDS_PER_MINUTE = {"en": 155, "hi": 140}
"""Just under the rates measured on the case's edge-tts renders (en 160, hi 143), so the
estimate errs long. The MP3's own length is checked again once it is rendered."""
AMOUNT_EXTRA_WORDS_HI = 3
"""The Hindi voice reads one ₹ token as several words: "चार लाख पचास हज़ार रुपये"."""
LEVELS = ("full", "short")
"""`short` drops the sentences a listener can most easily do without."""

AMOUNT = re.compile(r"₹(\d{1,3}(?:,\d{2,3})*)")
BODY_PARTS = {
    "knee": "घुटने",
    "hip": "कूल्हे",
    "shoulder": "कंधे",
    "ankle": "टखने",
    "wrist": "कलाई",
    "spine": "रीढ़",
    "back": "कमर",
}
SURGERY_WORDS = ("surgery", "reconstruction", "arthroscop", "ectomy", "plasty", "repair")
MONTHS_HI = (
    "जनवरी फ़रवरी मार्च अप्रैल मई जून जुलाई अगस्त सितंबर अक्टूबर नवंबर दिसंबर".split()  # noqa: SIM905
)
GAP_EN = {1: "one day", 2: "two days", 3: "three days"}
GAP_HI = {1: "एक दिन", 2: "दो दिन", 3: "तीन दिन"}


# -- facts ------------------------------------------------------------------------------


@dataclass(frozen=True)
class ClaimFacts:
    who: str
    kind: str
    """surgery | physio | hospital stay | visit"""
    body_part: str | None
    billed: int
    upfront: int
    final: int
    cashless: list[tuple[str, int]]
    """(policy_id, paise) settled directly with the hospital."""
    reimbursed: list[tuple[str, int]]
    """(policy_id, paise) paid back to the family, in settlement order."""
    paid_already: bool
    notify_by: date | None
    notify_gap_days: int | None
    notify_plans: list[str]
    file_by: date | None
    """The engine's filing deadline for reimbursement, when it is known."""
    file_within_days: int | None
    """The schedule's filing window, when the deadline depends on a discharge date."""


@dataclass(frozen=True)
class BriefingFacts:
    strategy_id: str
    names: list[str]
    first_plans: list[str]
    claims: list[ClaimFacts]
    upfront: int
    final: int
    order_changes_share: bool
    saves_upfront: bool
    lowest_si: tuple[str, int] | None
    amounts: frozenset[int]
    """Every amount the script may state, in paise. Anything else is a template bug."""


def _kind(description: str, setting: CareSetting) -> tuple[str, str | None]:
    text = description.lower()
    part = next((p for p in BODY_PARTS if re.search(rf"\b{p}\b", text)), None)
    if "physio" in text:
        return "physio", None
    if setting is CareSetting.INPATIENT:
        return ("surgery" if any(w in text for w in SURGERY_WORDS) else "hospital stay"), part
    return "visit", part


def briefing_facts(
    state: AgentState, strategy_id: str | None = None, *, today: date | None = None
) -> BriefingFacts:
    """Pull every number the briefing states from validated state; refuse unbalanced claims."""
    today = today or date.today()
    strategy = chosen_strategy(state, strategy_id)
    cases = {case.claim_id: case for case in state.cases}
    people = {p.person_id: p.full_name.split()[0] for p in state.people}
    claims, names, firsts = [], [], []
    amounts: set[int] = set()

    for adj in strategy.adjudications:
        steps = sorted(adj.steps, key=lambda s: s.position != "first")
        paid = sum(s.paid_paise for s in steps)
        if paid + adj.member_oop_paise != adj.billed_paise:
            raise ValueError(f"{adj.claim_id}: payments and out-of-pocket do not add up")
        case = cases[adj.claim_id]
        who = people.get(case.patient_id, case.patient_id)
        kind, part = _kind(case.description, case.setting)
        cashless = [(s.policy_id, s.paid_paise) for s in steps if s.cashless and s.paid_paise]
        back = [(s.policy_id, s.paid_paise) for s in steps if not s.cashless and s.paid_paise]
        schedules = [state.coverage[s.policy_id].schedule for s in steps]
        notify_by = gap = None
        if case.planned_date and case.setting is CareSetting.INPATIENT:
            hours = max(s.claim_filing.pre_admission_intimation_hours for s in schedules)
            gap = -(-hours // 24)
            notify_by = case.planned_date - timedelta(days=gap)
        deadlines = [s.filing_deadline for s in steps if not s.cashless and s.filing_deadline]
        file_by = min(deadlines) if deadlines else None
        window = None
        if back and not file_by:
            window = min(s.claim_filing.reimbursement_filing_days for s in schedules)
        claims.append(
            ClaimFacts(
                who=who,
                kind=kind,
                body_part=part,
                billed=adj.billed_paise,
                upfront=adj.upfront_cash_paise,
                final=adj.member_oop_paise,
                cashless=cashless,
                reimbursed=back,
                paid_already=bool(case.service_dates) and max(case.service_dates) <= today,
                notify_by=notify_by,
                notify_gap_days=gap,
                notify_plans=[s.policy_id for s in steps],
                file_by=file_by,
                file_within_days=window,
            )
        )
        if who not in names:
            names.append(who)
        firsts.append(steps[0].policy_id)
        amounts |= {adj.billed_paise, adj.upfront_cash_paise, adj.member_oop_paise}
        amounts |= {paise for _, paise in cashless + back}

    lowest = min(strategy.remaining_si_paise.items(), key=lambda kv: kv[1], default=None)
    amounts |= {strategy.upfront_cash_paise, strategy.total_oop_paise}
    if lowest:
        amounts.add(lowest[1])
    shares = {s.total_oop_paise for s in state.strategies}
    return BriefingFacts(
        strategy_id=strategy.strategy_id,
        names=names,
        first_plans=firsts,
        claims=claims,
        upfront=strategy.upfront_cash_paise,
        final=strategy.total_oop_paise,
        order_changes_share=len(shares) > 1,
        saves_upfront=strategy.upfront_cash_paise
        < max(s.upfront_cash_paise for s in state.strategies),
        lowest_si=lowest,
        amounts=frozenset(amounts),
    )


# -- scripts ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Briefing:
    language: str
    level: str
    sentences: list[str]

    @property
    def text(self) -> str:
        return "\n".join(self.sentences)

    @property
    def spoken(self) -> str:
        """What the voice reads. English amounts are spelled out; the Hindi voice reads ₹."""
        return spell_amounts(self.text) if self.language == "en" else self.text

    @property
    def amounts(self) -> list[int]:
        return [int(m.replace(",", "")) * 100 for m in AMOUNT.findall(self.text)]


_ONES = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
]
_TENS = ["_", "_", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]


def _under_100(n: int) -> str:
    if n < 20:
        return _ONES[n]
    return _TENS[n // 10] + (f"-{_ONES[n % 10]}" if n % 10 else "")


def rupees_in_words(rupees: int) -> str:
    """Indian grouping, as an Indian voice says it: 450000 -> four lakh fifty thousand."""
    if rupees == 0:
        return "zero"
    parts = []
    for unit, name in ((10**7, "crore"), (10**5, "lakh"), (1000, "thousand"), (100, "hundred")):
        if rupees >= unit:
            count = rupees // unit
            parts.append(f"{rupees_in_words(count) if count >= 100 else _under_100(count)} {name}")
            rupees %= unit
    if rupees:
        parts.append(_under_100(rupees))
    return " ".join(parts)


def spell_amounts(text: str) -> str:
    return AMOUNT.sub(lambda m: f"{rupees_in_words(int(m.group(1).replace(',', '')))} rupees", text)


def _inr(paise: int) -> str:
    return format_inr(paise)


def _and(items: list[str], word: str = "and") -> str:
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} {word} {items[-1]}"


def _day_en(d: date) -> str:
    return f"{d.day} {d.strftime('%B')}"


def _day_hi(d: date) -> str:
    return f"{d.day} {MONTHS_HI[d.month - 1]}"


def _plan_hi(policy_id: str) -> str:
    return plan_label(policy_id).replace("Plan ", "प्लान ")


def _thing_en(c: ClaimFacts) -> str:
    if c.kind == "physio":
        return "physio bill"
    return f"{c.body_part} {c.kind}" if c.body_part else c.kind


def _sole(c: ClaimFacts, f: BriefingFacts) -> bool:
    """A person's name says which claim is meant, and is shorter to hear than "surgery"."""
    return sum(other.who == c.who for other in f.claims) == 1


def _plans_en(policy_ids: list[str]) -> str:
    return "both plans" if len(policy_ids) == 2 else _and([plan_label(p) for p in policy_ids])


def _plans_hi(policy_ids: list[str]) -> str:
    return "दोनों प्लान" if len(policy_ids) == 2 else _and([_plan_hi(p) for p in policy_ids], "और")


def script_en(f: BriefingFacts, level: str = "full") -> Briefing:
    s: list[str] = []
    whose = f"{_and(f.names)}'s"
    firsts = sorted(set(f.first_plans))
    count = {1: "it", 2: "both of them"}.get(len(f.claims), "all of them")
    if len(firsts) == 1:
        s.append(
            f"Here is the plan for {whose} bills: use {plan_label(firsts[0])} first for {count}."
        )
    else:
        s.append(f"Here is the plan for {whose} bills.")

    for c in f.claims:
        lead = "" if len(firsts) == 1 else f" Use {plan_label(c.notify_plans[0])} first."
        if c.cashless:
            payers = _and([plan_label(p) for p, _ in c.cashless])
            direct = sum(p for _, p in c.cashless)
            s.append(
                f"{c.who}'s {_thing_en(c)} will cost {_inr(c.billed)}, and {payers} will pay "
                f"{_inr(direct)} of it straight to the hospital.{lead}"
            )
            if c.upfront:
                tail = ""
                if len(c.reimbursed) == 1 and c.reimbursed[0][1] == c.upfront:
                    tail = (
                        f", and {plan_label(c.reimbursed[0][0])} then pays all of that back to you"
                    )
                elif c.reimbursed:
                    back = [f"{plan_label(p)} pays back {_inr(v)}" for p, v in c.reimbursed]
                    tail = f", and then {_and(back)}"
                s.append(f"You pay {_inr(c.upfront)} when {c.who} goes home{tail}.")
                if c.final and c.reimbursed:
                    s.append(f"So {_inr(c.final)} stays with you.")
            else:
                s.append("You pay nothing at the hospital.")
            continue
        if c.paid_already:
            s.append(f"{c.who}'s {_thing_en(c)} was {_inr(c.billed)}, and you have paid it.{lead}")
        else:
            s.append(
                f"{c.who}'s {_thing_en(c)} will be {_inr(c.billed)}, and you pay it first.{lead}"
            )
        if c.reimbursed:
            (p0, v0), *rest = c.reimbursed
            back = [f"{plan_label(p0)} will pay you back {_inr(v0)}"]
            back += [f"{plan_label(p)} will pay back {_inr(v)}" for p, v in rest]
            end = f"{_inr(c.final)} stays with you" if c.final else "you get it all back"
            s.append(f"{_and(back)}, so {end}.")

    if len(f.claims) > 1:
        s.append(
            f"In total you pay {_inr(f.upfront)} first, "
            f"and in the end your share is {_inr(f.final)}."
        )
    if level == "full":
        if f.order_changes_share:
            s.append("This order keeps your share as low as it can be.")
        elif f.saves_upfront:
            when = "on the day" if any(c.cashless for c in f.claims) else "up front"
            s.append(
                "The order of the plans does not change your share, but "
                f"{plan_label(firsts[0])} first means you need far less cash {when}."
            )
        else:
            s.append("The order of the plans does not change your share.")
        if f.lowest_si:
            policy, left = f.lowest_si
            s.append(
                f"After this, {plan_label(policy)} will have {_inr(left)} left "
                "for the rest of the year."
            )

    limits = 0
    for c in f.claims:
        if c.notify_by and c.notify_gap_days:
            gap = GAP_EN.get(c.notify_gap_days, f"{c.notify_gap_days} days")
            about = f"{c.who}'s stay" if _sole(c, f) else f"the {c.kind}"
            s.append(
                f"Tell {_plans_en(c.notify_plans)} about {about} by {_day_en(c.notify_by)}, "
                f"{gap} before it starts."
            )
            limits += 1
    for c in f.claims:
        payers = [p for p, _ in c.reimbursed]
        claim = f"{c.who}'s claim" if _sole(c, f) else f"the {c.kind} claim"
        if c.file_by:
            s.append(f"Send {claim} to {_plans_en(payers)} by {_day_en(c.file_by)}.")
            limits += 1
        elif c.file_within_days:
            s.append(
                f"Send {claim} to {_plans_en(payers)} within {c.file_within_days} "
                "days of going home."
            )
            limits += 1
    if limits:
        these, are = (
            ("these time limits", "they are") if limits > 1 else ("this time limit", "it is")
        )
        s.append(f"We assumed {these} from the plan terms; {are} not set by law.")
    return Briefing("en", level, s)


def _thing_hi(c: ClaimFacts) -> tuple[str, str]:
    """(noun phrase with its owner, the noun alone) in correct gender agreement."""
    if c.kind == "physio":
        return f"{c.who} की फ़िज़ियोथेरेपी", "फ़िज़ियोथेरेपी"
    noun = {"surgery": "सर्जरी", "hospital stay": "अस्पताल में भर्ती", "visit": "इलाज"}[c.kind]
    part = BODY_PARTS.get(c.body_part or "")
    if part:
        return (
            f"{c.who} के {part} की {noun}" if noun != "इलाज" else f"{c.who} के {part} का {noun}",
            noun,
        )
    return (f"{c.who} का {noun}" if noun == "इलाज" else f"{c.who} की {noun}"), noun


def script_hi(f: BriefingFacts, level: str = "full") -> Briefing:
    s: list[str] = []
    names = _and(f.names, "और")
    firsts = sorted(set(f.first_plans))
    count = {1: "बिल", 2: "दोनों बिलों"}.get(len(f.claims), "सभी बिलों")
    if len(firsts) == 1:
        s.append(f"{names} के {count} के लिए पहले {_plan_hi(firsts[0])} का इस्तेमाल करें।")
    else:
        s.append(f"यह {names} के बिलों की योजना है।")

    for c in f.claims:
        lead = "" if len(firsts) == 1 else f" पहले {_plan_hi(c.notify_plans[0])} का इस्तेमाल करें।"
        owned = _thing_hi(c)[0]
        if c.cashless:
            payers = _and([_plan_hi(p) for p, _ in c.cashless], "और")
            direct = sum(p for _, p in c.cashless)
            s.append(
                f"{owned} का ख़र्च {_inr(c.billed)} होगा, और {payers} इसमें से {_inr(direct)} "
                f"सीधे अस्पताल को देगा।{lead}"
            )
            if c.upfront:
                tail = ""
                if len(c.reimbursed) == 1 and c.reimbursed[0][1] == c.upfront:
                    tail = f", और फिर {_plan_hi(c.reimbursed[0][0])} यह पूरी रक़म आपको लौटा देगा"
                elif c.reimbursed:
                    back = [f"{_plan_hi(p)} {_inr(v)}" for p, v in c.reimbursed]
                    tail = f", और फिर {_and(back, 'और')} लौटाएगा"
                s.append(f"{c.who} के घर जाते समय आप {_inr(c.upfront)} देंगे{tail}।")
                if c.final and c.reimbursed:
                    s.append(f"इसलिए {_inr(c.final)} का ख़र्च आपका रहेगा।")
            else:
                s.append("अस्पताल में आपको कुछ नहीं देना होगा।")
            continue
        if c.paid_already:
            s.append(f"{owned} का बिल {_inr(c.billed)} था, और आप इसे चुका चुके हैं।{lead}")
        else:
            s.append(f"{owned} का बिल {_inr(c.billed)} होगा, और आप इसे पहले चुकाएँगे।{lead}")
        if c.reimbursed:
            (p0, v0), *rest = c.reimbursed
            back = [f"{_plan_hi(p0)} आपको {_inr(v0)}"] + [
                f"{_plan_hi(p)} {_inr(v)}" for p, v in rest
            ]
            end = (
                f"इसलिए {_inr(c.final)} का ख़र्च आपका रहेगा"
                if c.final
                else "इसलिए पूरी रक़म आपको वापस मिल जाएगी"
            )
            s.append(f"{_and(back, 'और')} लौटाएगा, {end}।")

    if len(f.claims) > 1:
        s.append(
            f"कुल मिलाकर आप पहले {_inr(f.upfront)} देंगे, और आख़िर में आपका हिस्सा {_inr(f.final)} रहेगा।"
        )
    if level == "full":
        if f.order_changes_share:
            s.append("इस क्रम से आपका हिस्सा सबसे कम रहता है।")
        elif f.saves_upfront:
            when = "उस दिन" if any(c.cashless for c in f.claims) else "शुरू में"
            s.append(
                "क्रम बदलने से आपका हिस्सा नहीं बदलता, पर "
                f"{_plan_hi(firsts[0])} पहले लेने से {when} बहुत कम नक़द लगेगा।"
            )
        else:
            s.append("क्रम बदलने से आपका हिस्सा नहीं बदलता।")
        if f.lowest_si:
            policy, left = f.lowest_si
            s.append(f"इसके बाद इस साल {_plan_hi(policy)} में {_inr(left)} बचेंगे।")

    limits = 0
    for c in f.claims:
        if c.notify_by and c.notify_gap_days:
            about = f"{c.who} की भर्ती" if _sole(c, f) else _thing_hi(c)[1]
            gap = GAP_HI.get(c.notify_gap_days, f"{c.notify_gap_days} दिन")
            s.append(
                f"{about} से {gap} पहले, {_day_hi(c.notify_by)} तक, "
                f"{_plans_hi(c.notify_plans)} को बता दें।"
            )
            limits += 1
    for c in f.claims:
        claim = f"{c.who} का क्लेम" if _sole(c, f) else f"{_thing_hi(c)[1]} का क्लेम"
        payers = [p for p, _ in c.reimbursed]
        if c.file_by:
            s.append(f"{claim} {_day_hi(c.file_by)} तक {_plans_hi(payers)} को भेजें।")
            limits += 1
        elif c.file_within_days:
            s.append(f"{claim} घर जाने के {c.file_within_days} दिन के अंदर {_plans_hi(payers)} को भेजें।")
            limits += 1
    if limits:
        s.append(
            "ये समय-सीमाएँ हमने प्लान की शर्तों से मानी हैं; ये क़ानून से तय नहीं हैं।"
            if limits > 1
            else "यह समय-सीमा हमने प्लान की शर्तों से मानी है; यह क़ानून से तय नहीं है।"
        )
    return Briefing("hi", level, s)


SCRIPTS: dict[str, Callable[[BriefingFacts, str], Briefing]] = {"en": script_en, "hi": script_hi}


# -- gate -------------------------------------------------------------------------------


@dataclass(frozen=True)
class Readability:
    fk_grade: float | None
    smog_grade: float | None
    seconds: float
    """Estimated from the spoken word count; replaced by the MP3's length once rendered."""
    longest_sentence: int


def _words(sentence: str) -> int:
    return len(sentence.split())


def measure(b: Briefing) -> Readability:
    spoken = b.spoken
    words = len(spoken.split())
    if b.language == "en":
        fk, smog = textstat.flesch_kincaid_grade(spoken), textstat.smog_index(spoken)
    else:
        fk = smog = None
        words += AMOUNT_EXTRA_WORDS_HI * len(b.amounts)
    seconds = words / WORDS_PER_MINUTE.get(b.language, 140) * 60
    return Readability(fk, smog, round(seconds, 1), max(_words(x) for x in b.sentences))


def gate(
    b: Briefing, facts: BriefingFacts, *, reference: Briefing | None = None
) -> tuple[Readability, list[ValidationIssue]]:
    """Grade, length and duration misses are retryable (a shorter script); amount errors not."""
    r = measure(b)
    issues: list[ValidationIssue] = []

    def add(check: str, message: str, *, retryable: bool = True, hint: str = "") -> None:
        issues.append(
            ValidationIssue(
                node=NODE,
                check=check,
                message=f"{b.language} briefing ({b.level}): {message}",
                retryable=retryable,
                hint=hint,
            )
        )

    low, high = GRADE_RANGE
    for name, grade in (("Flesch-Kincaid", r.fk_grade), ("SMOG", r.smog_grade)):
        if grade is not None and not low <= grade <= high:
            add(
                "reading_grade",
                f"{name} grade {grade:.1f} outside {low:g}-{high:g}",
                hint="use the shorter script",
            )
    if r.seconds > MAX_SECONDS:
        add(
            "duration",
            f"about {r.seconds:.0f} s, over {MAX_SECONDS:.0f} s",
            hint="use the shorter script",
        )
    if r.longest_sentence > MAX_SENTENCE_WORDS:
        add(
            "sentence_length",
            f"a sentence of {r.longest_sentence} words",
            hint="use the shorter script",
        )
    unknown = sorted(set(b.amounts) - facts.amounts)
    if unknown:
        add(
            "amount_unverified",
            "states amounts the engine did not produce: " + ", ".join(_inr(p) for p in unknown),
            retryable=False,
        )
    if reference is not None and sorted(b.amounts) != sorted(reference.amounts):
        add(
            "amount_parity", f"amounts differ from the {reference.language} script", retryable=False
        )
    return r, issues


@dataclass(frozen=True)
class ScriptResult:
    briefing: Briefing
    readability: Readability
    issues: list[ValidationIssue] = field(default_factory=list)
    """Left after the last attempt: readability misses become warnings for a person."""


@dataclass
class Composed:
    level: str
    scripts: dict[str, ScriptResult]
    trace: list[TraceEvent] = field(default_factory=list)

    @property
    def issues(self) -> list[ValidationIssue]:
        return [i for r in self.scripts.values() for i in r.issues]


def compose(facts: BriefingFacts, languages: tuple[str, ...] = LANGUAGES) -> Composed:
    """Try each level in turn until every language passes the gate at that level.

    All languages share one level, so the Hindi briefing states exactly the amounts of the
    English one. Whatever is left after the shortest level goes to a person.
    """
    trace: list[TraceEvent] = []
    for attempt, level in enumerate(LEVELS, start=1):
        results: dict[str, tuple[Briefing, Readability, list[ValidationIssue]]] = {}
        reference: Briefing | None = None
        for language in languages:
            briefing = SCRIPTS[language](facts, level)
            readability, issues = gate(briefing, facts, reference=reference)
            reference = reference or briefing
            results[language] = (briefing, readability, issues)
            trace.append(
                note(
                    TraceEventType.TOOL_CALL,
                    f"{language} briefing gate ({level})",
                    attempt=attempt,
                    fk_grade=readability.fk_grade,
                    smog_grade=readability.smog_grade,
                    seconds=readability.seconds,
                    failed=[i.check for i in issues],
                )
            )
        issues = [i for _, _, found in results.values() for i in found]
        if not issues or any(not i.retryable for i in issues) or level == LEVELS[-1]:
            break
        trace.append(
            note(
                TraceEventType.RETRY,
                "briefing: retry every language with the shorter script",
                reasons=[i.message for i in issues],
            )
        )

    def settle(found: list[ValidationIssue]) -> list[ValidationIssue]:
        return [
            i.model_copy(update={"severity": Severity.WARNING, "retryable": False})
            if i.retryable
            else i
            for i in found
        ]

    scripts = {lang: ScriptResult(b, r, settle(found)) for lang, (b, r, found) in results.items()}
    left = sum(len(r.issues) for r in scripts.values())
    trace.append(
        note(
            TraceEventType.DECISION,
            "briefing: " + ("passed the gate" if not left else f"{left} issue(s) for human review"),
            level=level,
            languages=list(languages),
        )
    )
    return Composed(level, scripts, trace)


# -- speech -----------------------------------------------------------------------------

VOICES = {"en": "en-IN-NeerjaNeural", "hi": "hi-IN-SwaraNeural"}
MP3_BITS_PER_SECOND = 48_000
"""edge-tts returns constant-bit-rate audio-24khz-48kbitrate-mono-mp3 with no tags."""
PRERENDERED = Path(__file__).parent / "prerendered"

Synthesise = Callable[[str, str], bytes]
"""(spoken text, voice) -> MP3 bytes."""


def edge_synthesise(text: str, voice: str) -> bytes:
    import edge_tts  # network client; imported late so the scripts work without it

    async def run() -> bytes:
        chunks = []
        async for chunk in edge_tts.Communicate(text, voice).stream():
            if chunk["type"] == "audio":
                chunks.append(chunk["data"])
        return b"".join(chunks)

    data = asyncio.run(run())
    if not data:
        raise RuntimeError("edge-tts returned no audio")
    return data


def mp3_seconds(data: bytes) -> float:
    return round(len(data) * 8 / MP3_BITS_PER_SECOND, 1)


def spoken_sha256(b: Briefing) -> str:
    return hashlib.sha256(b.spoken.encode()).hexdigest()


def prerendered(b: Briefing, directory: Path = PRERENDERED) -> bytes | None:
    """The committed MP3 for this script, only if it was rendered from exactly this text."""
    sidecar, mp3 = (
        directory / f"briefing_{b.language}.json",
        directory / f"briefing_{b.language}.mp3",
    )
    if not (sidecar.exists() and mp3.exists()):
        return None
    meta = json.loads(sidecar.read_text(encoding="utf-8"))
    if meta.get("sha256") != spoken_sha256(b) or meta.get("voice") != VOICES[b.language]:
        return None
    return mp3.read_bytes()


def sidecar(b: Briefing, data: bytes) -> dict[str, object]:
    return {
        "language": b.language,
        "level": b.level,
        "voice": VOICES[b.language],
        "sha256": spoken_sha256(b),
        "seconds": mp3_seconds(data),
        "spoken": b.spoken,
    }


@dataclass
class BriefingOutput:
    composed: Composed
    artifacts: list[OutputArtifact] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    issues: list[ValidationIssue] = field(default_factory=list)
    trace: list[TraceEvent] = field(default_factory=list)


def _shown(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def write_briefing(
    state: AgentState,
    out_dir: Path,
    *,
    strategy_id: str | None = None,
    today: date | None = None,
    languages: tuple[str, ...] = LANGUAGES,
    synthesise: Synthesise = edge_synthesise,
    offline: bool | None = None,
    prerendered_dir: Path = PRERENDERED,
) -> BriefingOutput:
    """Write each language's script and MP3; returns artifacts, notes, issues and trace.

    Offline, or when speech fails, the committed MP3 is used only if its sidecar hash shows
    it says exactly this script. A script with a wrong amount is never voiced.
    """
    offline = get_settings().offline if offline is None else offline
    composed = compose(briefing_facts(state, strategy_id, today=today), languages)
    out = BriefingOutput(composed, issues=list(composed.issues), trace=list(composed.trace))
    out_dir.mkdir(parents=True, exist_ok=True)

    for language, result in composed.scripts.items():
        b, r = result.briefing, result.readability
        script = out_dir / f"briefing_{language}.txt"
        script.write_text(b.text + "\n", encoding="utf-8")
        grades = f", FK {r.fk_grade:.1f}, SMOG {r.smog_grade:.1f}" if r.fk_grade is not None else ""
        out.artifacts.append(
            OutputArtifact(
                kind="audio_script",
                path=_shown(script),
                description=f"Briefing script ({b.level}{grades})",
                language=language,
            )
        )
        if any(i.severity is Severity.ERROR for i in result.issues):
            out.notes.append(f"{language} audio not made: the script failed an amount check")
            continue

        data, source = None, "edge-tts"
        if not offline:
            try:
                data = synthesise(b.spoken, VOICES[language])
            except Exception as exc:  # any speech failure falls back to the committed MP3
                out.notes.append(f"{language} speech failed: {type(exc).__name__}: {exc}"[:200])
        if data is None:
            data, source = prerendered(b, prerendered_dir), "pre-rendered"
            if data is None:
                out.notes.append(
                    f"{language} audio not made: "
                    + ("offline" if offline else "speech failed")
                    + " and no pre-rendered MP3 matches this script"
                )
                continue

        mp3 = out_dir / f"briefing_{language}.mp3"
        mp3.write_bytes(data)
        seconds = mp3_seconds(data)
        out.trace.append(
            note(
                TraceEventType.TOOL_CALL,
                f"{language} briefing audio",
                source=source,
                voice=VOICES[language],
                seconds=seconds,
            )
        )
        if seconds > MAX_SECONDS:
            out.issues.append(
                ValidationIssue(
                    node=NODE,
                    check="audio_duration",
                    message=f"{language} briefing audio is {seconds:.0f} s, "
                    f"over {MAX_SECONDS:.0f} s",
                    severity=Severity.WARNING,
                    retryable=False,
                )
            )
        out.artifacts.append(
            OutputArtifact(
                kind="audio",
                path=_shown(mp3),
                description=f"Spoken briefing, {seconds:.0f} s ({source})",
                language=language,
            )
        )
    return out
