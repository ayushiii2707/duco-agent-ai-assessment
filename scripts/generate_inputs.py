"""Generate the four synthetic input documents in inputs/.

    uv run python scripts/generate_inputs.py [--out inputs]

Everything is fictional and seeded, so a re-run reproduces the same files. The document
content below must agree with tests/fixtures/extracted_cases.json; tests/unit/
test_generate_inputs.py checks that it does.
"""

import argparse
import contextlib
import random
import tempfile
from dataclasses import dataclass
from datetime import date, timedelta
from functools import cache
from pathlib import Path

import cv2
import numpy as np
from augraphy import (
    AugraphyPipeline,
    InkBleed,
    Jpeg,
    NoiseTexturize,
    SubtleNoise,
)
from PIL import Image, ImageDraw, ImageFont

SEED = 2026
FONTS = Path(__file__).parent / "fonts"
A4 = (1240, 1754)  # 150 dpi
INK, GREY, RULE, BLUE_INK, RED_STAMP = "#1a1a1a", "#555555", "#9a9a9a", "#1d2f8c", "#b3261e"


# --------------------------------------------------------------------------------------
# Content (single source of truth for the documents)
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Line:
    description: str
    detail: str
    dates: str
    qty: int
    rate_rupees: int

    @property
    def amount_rupees(self) -> int:
        return self.qty * self.rate_rupees


def _sessions() -> list[date]:
    days, d = [], date(2026, 10, 5)
    while d <= date(2026, 11, 20):
        if d.weekday() in (0, 4):  # Mondays and Fridays
            days.append(d)
        d += timedelta(days=1)
    return days


PT_SESSIONS = _sessions()
PT_PROVIDER = "Bandstand Physiotherapy Centre"
PT_LINES = [
    Line(
        "Initial physiotherapy assessment (low complexity)",
        "History, posture & movement screen, outcome measures",
        "05/10/2026",
        1,
        2_000,
    ),
    Line(
        "Therapeutic exercise session, 45 min",
        "Core stabilisation, lumbar mobility, graded strengthening",
        "05/10/2026 - 20/11/2026 (log below)",
        len(PT_SESSIONS),
        2_000,
    ),
]

HOSPITAL = "Seaview Orthopaedic & Sports Injury Hospital"
SURGEON = "Dr. Rohan Mehta"
EST_PLANNED = date(2026, 12, 15)
EST_STAY_DAYS = 2
EST_ROOM = "Twin sharing (₹2,500/day, included in package)"
EST_LINES = [
    Line(
        "Arthroscopic ACL reconstruction - package",
        "Hamstring autograft; surgeon & anaesthetist fees, OT, implants,\n"
        "2-day twin-sharing stay, routine medicines",
        "",
        1,
        3_50_000,
    ),
    Line(
        "Arthroscopic partial medial meniscectomy",
        "Additional procedure, same sitting",
        "",
        1,
        1_00_000,
    ),
]


@dataclass(frozen=True)
class RoomOption:
    """One bed-category column of the bill estimate; amounts follow EST_LINES' order."""

    name: str
    bed_rupees: int
    line_rupees: tuple[int, ...]

    @property
    def total_rupees(self) -> int:
        return sum(self.line_rupees)


# Indian bill estimates price every bed category side by side; the patient's choice is
# marked by hand. Single (₹4,500/day) is over Plan B's ₹3,000/day room-rent cap, so reading
# the wrong column would wrongly trigger a proportionate deduction.
EST_OPTIONS = [
    RoomOption("Standard (3-bed)", 1_800, (3_20_000, 90_000)),
    RoomOption("Twin sharing", 2_500, (3_50_000, 1_00_000)),
    RoomOption("Single", 4_500, (3_90_000, 1_10_000)),
]
EST_CHOSEN = "Twin sharing"

MRI_FINDINGS = {
    "acl": "Complete tear of the anterior cruciate ligament in its mid-substance, with "
    "discontinuity of fibres and a lax, wavy residual stump.",
    "medial_meniscus": "Oblique tear of the posterior horn of the medial meniscus extending "
    "to the inferior articular surface. No displaced meniscal fragment.",
}
MRI_IMPRESSION = [
    "Complete tear of the anterior cruciate ligament, right knee.",
    "Oblique tear of the posterior horn of the medial meniscus, right knee.",
    "Bone contusions of the lateral femoral condyle and posterolateral tibial plateau "
    "(pivot-shift pattern).",
    "Moderate joint effusion.",
]

TRANSCRIPT = """\
VOICE NOTE - automatic transcript
Recorded: 02 Dec 2026, 21:14 | Duration: 2 min 41 s | Speakers: Priya Sen, Aarav Sen

[00:00] Priya: Hi. Okay, so this is about our health insurance, for both of us. I'm Priya \
Sen, and Aarav is here with me.
[00:07] Aarav: Hi.
[00:08] Priya: So, we both have group health policies from work. Mine is with Insurer1 and \
Aarav's is with Insurer2, and each of us is also added on the other one's policy as a \
spouse. So technically we have two policies each.
[00:22] Priya: First thing is my physiotherapy. I've had lower back pain for a while, and \
from the 5th of October I did an assessment and then fourteen sessions at Bandstand \
Physiotherapy, the last one on the 20th of November. I've already paid the full thirty \
thousand rupees. I want to claim it, but I don't know which insurer to send it to first.
[00:45] Aarav: And then my knee. I twisted my right knee playing football on the 8th of \
November. The MRI on the 12th showed a complete ACL tear and a tear in the medial meniscus.
[00:57] Aarav: Dr. Mehta at Seaview Orthopaedic says I need arthroscopic surgery, ACL \
reconstruction plus the meniscus part. The estimate is four and a half lakh, and the \
admission is planned for the 15th of December.
[01:12] Priya: HR told me my policy has a deductible and something about it rolling over \
between claims? I honestly didn't follow. Mujhe bas yeh samajhna hai ki total kitna lagega.
[01:24] Aarav: Also the hospital asked if we want cashless. I think they have a tie-up with \
one of our insurers, not sure which one.
[01:31] Priya: So what we need, um: which insurance should we use first for each claim, \
and exactly how much we will pay from our own pocket, in rupees. And how much we have to \
pay upfront at the hospital.
[01:44] Aarav: Please also prepare the pre-authorization letters for the surgery, for both \
insurers.
[01:50] Priya: And a simple picture showing where the money goes, who pays what.
[01:56] Aarav: And a short audio summary we can listen to. In English, and in Hindi also, \
because my parents will want to hear it.
[02:05] Priya: The physio bill, the MRI report and the surgeon's estimate are attached. \
Thank you!
"""


# --------------------------------------------------------------------------------------
# Raster rendering helpers
# --------------------------------------------------------------------------------------


@cache
def font(size: int, weight: str = "Regular", hand: bool = False) -> ImageFont.FreeTypeFont:
    face = ImageFont.truetype(str(FONTS / ("Caveat.ttf" if hand else "NotoSans.ttf")), size)
    face.set_variation_by_name(weight)
    return face


def _inr(rupees: int) -> str:
    digits = str(rupees)
    head, groups = digits[:-3], [digits[-3:]]
    while head:
        groups.insert(0, head[-2:])
        head = head[:-2]
    return ",".join(groups)


class Page:
    def __init__(self, size: tuple[int, int] = A4) -> None:
        self.image = Image.new("RGB", size, "white")
        self.draw = ImageDraw.Draw(self.image)
        self.width = size[0]

    def text(self, xy, s, size=22, weight="Regular", fill=INK, anchor="la") -> None:
        self.draw.text(xy, s, font=font(size, weight), fill=fill, anchor=anchor)

    def rule(self, y, x0=80, x1=None, fill=RULE, width=2) -> None:
        self.draw.line([(x0, y), (x1 or self.width - 80, y)], fill=fill, width=width)

    def hand(self, xy, s, size=44, angle=0.0, fill=BLUE_INK) -> None:
        """Handwriting on a transparent layer, rotated a little like a real pen note."""
        face = font(size, "Regular", hand=True)
        left, top, right, bottom = face.getbbox(s)
        layer = Image.new("RGBA", (right - left + 20, bottom - top + 20), (0, 0, 0, 0))
        ImageDraw.Draw(layer).text((10 - left, 10 - top), s, font=face, fill=fill)
        layer = layer.rotate(angle, expand=True, resample=Image.BICUBIC)
        self.image.paste(layer, xy, layer)

    def stamp(self, xy, s, angle=-12.0) -> None:
        face = font(54, "Bold")
        left, top, right, bottom = face.getbbox(s)
        w, h = right - left + 48, bottom - top + 36
        layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        d.rounded_rectangle([3, 3, w - 4, h - 4], radius=10, outline=RED_STAMP, width=5)
        d.text((24 - left, 18 - top), s, font=face, fill=RED_STAMP)
        layer = layer.rotate(angle, expand=True, resample=Image.BICUBIC)
        alpha = layer.getchannel("A").point(lambda a: int(a * 0.75))
        layer.putalpha(alpha)
        self.image.paste(layer, xy, layer)


def _table(page: Page, top: int, lines: list[Line], show_dates: bool) -> int:
    cols = {"#": 80, "desc": 130, "qty": 840, "rate": 990, "amount": 1160}
    page.draw.rectangle([80, top, page.width - 80, top + 46], fill="#ececec")
    y = top + 10
    page.text((cols["#"] + 8, y), "#", 20, "SemiBold")
    page.text((cols["desc"], y), "Description", 20, "SemiBold")
    page.text((cols["qty"], y), "Qty", 20, "SemiBold", anchor="ra")
    page.text((cols["rate"], y), "Rate (₹)", 20, "SemiBold", anchor="ra")
    page.text((cols["amount"], y), "Amount (₹)", 20, "SemiBold", anchor="ra")
    y = top + 62
    for i, line in enumerate(lines, start=1):
        page.text((cols["#"] + 8, y), str(i), 21)
        page.text((cols["desc"], y), line.description, 21, "Medium")
        page.text((cols["qty"], y), str(line.qty), 21, anchor="ra")
        page.text((cols["rate"], y), _inr(line.rate_rupees), 21, anchor="ra")
        page.text((cols["amount"], y), _inr(line.amount_rupees), 21, anchor="ra")
        notes = line.detail.split("\n")
        if show_dates and line.dates:
            notes.append(f"Date(s): {line.dates}")
        for j, note_text in enumerate(notes):
            page.text((cols["desc"], y + 32 + 26 * j), note_text, 18, fill=GREY)
        y += 54 + 26 * len(notes)
        page.rule(y - 14, fill="#d6d6d6", width=1)
    total = sum(line.amount_rupees for line in lines)
    page.rule(y, fill=INK, width=2)
    page.text((cols["rate"], y + 16), "TOTAL", 24, "Bold", anchor="ra")
    page.text((cols["amount"], y + 16), f"₹{_inr(total)}", 24, "Bold", anchor="ra")
    return y + 70


def render_pt_invoice() -> Image.Image:
    page = Page()
    page.draw.rectangle([0, 0, page.width, 170], fill="#0f5c5a")
    page.text((80, 40), PT_PROVIDER, 40, "Bold", fill="white")
    page.text(
        (80, 100),
        "14 Bandstand Promenade, Bandra (W), Mumbai 400050  ·  +91 22 4000 1184",
        20,
        fill="#dff1ef",
    )
    page.text((80, 210), "TAX INVOICE / RECEIPT", 30, "Bold")
    page.text((page.width - 80, 212), "Invoice No: BPC/26-27/1184", 21, anchor="ra")
    page.text((page.width - 80, 244), "Invoice Date: 20/11/2026", 21, anchor="ra")
    page.rule(290)
    rows = [
        ("Patient", "Priya Sen"),
        ("Age / Sex", "33 / F"),
        ("Referred by", "Dr. Anil Kulkarni, MBBS, MD (General Medicine)"),
        ("Diagnosis", "Chronic low back pain (non-radicular)"),
        ("Treating physiotherapist", "Dr. Neha Kapoor, BPT, MPT (Musculoskeletal)"),
    ]
    y = 312
    for label, value in rows:
        page.text((80, y), label, 21, fill=GREY)
        page.text((400, y), value, 21, "Medium")
        y += 40
    y = _table(page, y + 24, PT_LINES, show_dates=True)
    page.text((80, y), "Amount in words: Rupees Thirty Thousand only", 21, "Medium")
    page.text((80, y + 40), "GST: not applicable (healthcare services, exempt)", 19, fill=GREY)
    y += 100
    page.text((80, y), "Session log (therapeutic exercise)", 22, "SemiBold")
    y += 42
    for i, day in enumerate(PT_SESSIONS):
        col, row = divmod(i, 7)
        page.text((100 + col * 330, y + row * 34), f"{i + 1:>2}.  {day:%a %d/%m/%Y}", 19)
    y += 7 * 34 + 30
    page.rule(y)
    page.text(
        (80, y + 22), "Payment received: ₹30,000 by UPI on 20/11/2026. Thank you.", 21, "Medium"
    )
    page.text(
        (80, y + 60),
        "Outpatient treatment. Original receipt for insurance reimbursement.",
        19,
        fill=GREY,
    )
    page.stamp((780, y - 250), "PAID")
    page.hand((820, y + 120), "Neha Kapoor", 56, angle=4)
    page.text((830, y + 205), "Treating physiotherapist", 18, fill=GREY)
    return page.image


def _cell(page: Page, box, text: str, size=19, weight="Regular", align="c", fill=INK) -> None:
    """Text inside a grid cell: centred (c) or left (l), one or more lines."""
    x0, y0, x1, y1 = box
    lines = text.split("\n")
    step = size + 6
    y = (y0 + y1) / 2 - step * (len(lines) - 1) / 2
    for line in lines:
        if align == "c":
            page.text(((x0 + x1) / 2, y), line, size, weight, fill, anchor="mm")
        else:
            page.text((x0 + 10, y), line, size, weight, fill, anchor="lm")
        y += step


def _seal(page: Page, centre, radius=58) -> None:
    """A round accreditation seal, like the ones printed on hospital letterheads."""
    cx, cy = centre
    d = page.draw
    d.ellipse([cx - radius, cy - radius, cx + radius, cy + radius], outline="#8a6d1d", width=4)
    d.ellipse(
        [cx - radius + 12, cy - radius + 12, cx + radius - 12, cy + radius - 12],
        outline="#8a6d1d",
        width=2,
    )
    page.text((cx, cy - 12), "NABH", 22, "Bold", fill="#8a6d1d", anchor="mm")
    page.text((cx, cy + 14), "ACCREDITED", 12, "SemiBold", fill="#8a6d1d", anchor="mm")


def _logo(page: Page, xy) -> None:
    """The hospital's mark: a cross inside a wave, in its blue."""
    x, y = xy
    blue = "#123d6b"
    page.draw.rounded_rectangle([x, y, x + 90, y + 90], radius=18, outline=blue, width=5)
    page.draw.rectangle([x + 36, y + 16, x + 54, y + 74], fill=blue)
    page.draw.rectangle([x + 16, y + 36, x + 74, y + 54], fill=blue)
    page.text((x + 45, y + 108), "SEAVIEW", 18, "Bold", fill=blue, anchor="mm")


def render_estimate() -> Image.Image:
    page = Page()
    d = page.draw
    _seal(page, (140, 110))
    _logo(page, (1060, 50))
    page.text((page.width // 2, 62), HOSPITAL.upper(), 30, "Bold", fill="#123d6b", anchor="ma")
    page.text(
        (page.width // 2, 106),
        "Plot 7, Carter Road, Khar (W), Mumbai - 400 052",
        20,
        "Medium",
        anchor="ma",
    )
    page.text(
        (page.width // 2, 136),
        "Tel: +91 22 4567 0937  ·  billing@seaview-ortho.example",
        18,
        fill=GREY,
        anchor="ma",
    )
    page.text((page.width // 2, 178), "BILL ESTIMATE", 26, "Bold", anchor="ma")
    d.line([(page.width // 2 - 100, 212), (page.width // 2 + 100, 212)], fill=INK, width=2)

    left, label_x, right = 70, 400, page.width - 70
    info = [
        ("Date:", "24/11/2026"),
        ("Estimate No:", "SOSH/EST/2026/0937"),
        ("Patient Name:", "AARAV SEN"),
        ("UHID/IP No:", "SOSH-221874"),
        ("Age / Sex:", "35 / M"),
        ("Doctor Name:", f"{SURGEON.upper()}, MS (ORTHO)"),
        (
            "Diagnosis:",
            "Complete ACL tear with tear of posterior horn of medial\n"
            "meniscus, right knee (MRI dated 12/11/2026)",
        ),
        (
            "Surgery/Procedure:",
            "ARTHROSCOPIC ACL RECONSTRUCTION (HAMSTRING AUTOGRAFT)\n"
            "+ PARTIAL MEDIAL MENISCECTOMY, RIGHT KNEE",
        ),
        ("Date of Admission:", ""),
        ("Mode of payment:", "INSURANCE / TPA (CASHLESS IF PRE-AUTHORISED)"),
        ("Expected Duration of stay:", f"{EST_STAY_DAYS} DAYS (WARD); ICU NOT EXPECTED"),
    ]
    y = 240
    for label, value in info:
        h = 34 if "\n" not in value else 60
        d.rectangle([left, y, label_x, y + h], outline=INK, width=2)
        d.rectangle([label_x, y, right, y + h], outline=INK, width=2)
        _cell(page, (left, y, label_x, y + h), label, 19, "SemiBold", align="l")
        _cell(page, (label_x, y, right, y + h), value, 19, "Medium")
        if label == "Date of Admission:":
            page.hand(
                (label_x + 250, y - 14),
                f"{EST_PLANNED:%d/%m/%y}  ({EST_PLANNED:%a})",
                44,
                angle=1.5,
            )
        y += h

    # Price grid: one column per bed category, plus remarks.
    y += 22
    cols = [left, 360, 565, 770, 975, right]
    shade = "#dcdcdc"

    def row(label, values, h=36, weight="Regular", fill_row=None, span=None, remark=""):
        nonlocal y
        if fill_row:
            d.rectangle([left, y, right, y + h], fill=fill_row)
        d.rectangle([cols[0], y, cols[1], y + h], outline=INK, width=2)
        _cell(page, (cols[0], y, cols[1], y + h), label, 18, "SemiBold", align="l")
        if span is not None:
            d.rectangle([cols[1], y, cols[4], y + h], outline=INK, width=2)
            _cell(page, (cols[1], y, cols[4], y + h), span, 18, weight)
        else:
            for i, value in enumerate(values):
                d.rectangle([cols[1 + i], y, cols[2 + i], y + h], outline=INK, width=2)
                _cell(page, (cols[1 + i], y, cols[2 + i], y + h), value, 19, weight)
        d.rectangle([cols[4], y, cols[5], y + h], outline=INK, width=2)
        if remark:
            _cell(page, (cols[4], y, cols[5], y + h), remark, 17, "SemiBold")
        y += h

    grid_top = y
    row("Bed category", [o.name for o in EST_OPTIONS], weight="Bold", fill_row=shade)
    row("Bed charges", [f"{o.bed_rupees}/- per day" for o in EST_OPTIONS])
    row("Ward", [], span=f"{EST_STAY_DAYS} days bed charges included in the PKG")
    row("ICU", [], span="SOS")
    row("IP visits", [], span="Consultant visits included in the PKG")
    grid_labels = [
        "ACL reconstruction\nPKG (surgeon, OT,\nanaesthesia)",
        "Partial medial\nmeniscectomy\n(same sitting)",
    ]
    for n, name in enumerate(grid_labels):
        row(name, [_inr(o.line_rupees[n]) for o in EST_OPTIONS], h=74)
    row("Implants", [], span="Included in the PKG (fixation devices)")
    row(
        "Investigations",
        [],
        h=56,
        remark="APPROX",
        span="Routine pre-op included; high-end investigations,\n"
        "medicines & consumables charged at actuals",
    )
    row("Physiotherapy", [], span="As per actual")
    row(
        "Total",
        [_inr(o.total_rupees) for o in EST_OPTIONS],
        h=44,
        weight="Bold",
        fill_row=shade,
        remark="APPROX",
    )
    d.rectangle([left, y, right, y + 44], outline=INK, width=2)
    page.text(
        (page.width // 2, y + 22),
        "5% GST WILL BE ADDED ON ROOM RENT 5000/- PER DAY & ABOVE",
        21,
        "Bold",
        anchor="mm",
    )
    grid_bottom = y
    y += 44

    # The billing desk's pen marks: the chosen column ringed, a tick, a bracket, the amount.
    chosen = next(i for i, o in enumerate(EST_OPTIONS) if o.name == EST_CHOSEN)
    cx0, cx1 = cols[1 + chosen], cols[2 + chosen]
    ring = Image.new("RGBA", page.image.size, (0, 0, 0, 0))
    rd = ImageDraw.Draw(ring)
    rd.ellipse([cx0 + 6, grid_top - 8, cx1 - 6, grid_top + 44], outline=BLUE_INK, width=4)
    rd.ellipse([cx0 + 2, grid_bottom - 50, cx1 - 2, grid_bottom + 6], outline=BLUE_INK, width=4)
    rd.line(
        [
            (right + 12, grid_top + 300),
            (right + 34, grid_top + 330),
            (right + 34, grid_bottom - 60),
            (right + 12, grid_bottom - 30),
        ],
        fill=BLUE_INK,
        width=3,
    )
    tick = [(cx1 - 34, grid_top + 2), (cx1 - 22, grid_top + 18), (cx1 + 4, grid_top - 22)]
    rd.line(tick, fill=BLUE_INK, width=5, joint="curve")
    page.image.paste(ring, (0, 0), ring)

    page.hand((80, y + 14), "Twin opted - Rs. Four Lakh Fifty Thousand only", 42, angle=-1.5)
    terms = [
        "1. This is an estimate; the final bill may vary with clinical course and length of stay.",
        "2. Cashless treatment is subject to insurer / TPA pre-authorisation.",
        "3. Estimate valid for 30 days from the date above.",
    ]
    y += 86
    for term in terms:
        page.text((80, y), term, 17, fill=GREY)
        y += 28
    page.hand((90, y + 12), "Pt has 2 policies - send pre-auth to both", 42, angle=-2)
    page.hand((90, y + 70), "Pre-op: CBC, ECG, PAC on 13/12", 38, angle=-1)
    page.hand((880, y + 30), "R. Mehta", 58, angle=5)
    page.text((890, y + 108), f"{SURGEON}", 18, fill=GREY)
    page.rule(page.image.height - 70, x0=70, x1=right, fill=INK, width=1)
    page.text(
        (page.width // 2, page.image.height - 52),
        "Regd. office: Seaview Healthcare Pvt. Ltd., Plot 7, Carter Road, Khar (W), Mumbai"
        " 400052  ·  Fictional hospital for a test case",
        14,
        fill=GREY,
        anchor="ma",
    )
    return page.image


# --------------------------------------------------------------------------------------
# Degradation: a flatbed scan and a phone photo
# --------------------------------------------------------------------------------------


def _augment(pipeline: AugraphyPipeline, image: np.ndarray) -> np.ndarray:
    # Augraphy always writes copies of its inputs to ./augraphy_cache; keep that out of the repo.
    with tempfile.TemporaryDirectory() as scratch, contextlib.chdir(scratch):
        return pipeline(image)


def scan(image: Image.Image, seed: int) -> Image.Image:
    rgb = np.array(image)
    pipeline = AugraphyPipeline(
        ink_phase=[InkBleed(intensity_range=(0.2, 0.3), kernel_size=(3, 3), severity=(0.2, 0.25))],
        paper_phase=[
            NoiseTexturize(sigma_range=(2, 4), turbulence_range=(2, 3)),
            SubtleNoise(subtle_range=6),
        ],
        post_phase=[Jpeg(quality_range=(80, 85))],
        random_seed=seed,
    )
    scanned = _augment(pipeline, rgb)
    # A slightly crooked page on the scanner bed, for the deskew step to correct.
    h, w = scanned.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), 1.1, 1.0)
    tilted = cv2.warpAffine(scanned, matrix, (w, h), borderValue=(248, 248, 246))
    return Image.fromarray(tilted)


def _fold_and_curl(doc: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A sheet folded in three to fit an envelope, then carried: creases, wrinkles, a curl."""
    h, w = doc.shape[:2]
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    # The bottom-right corner lifts off the desk.
    curl = 9.0 * (xs / w) ** 2 * (ys / h) ** 3
    dx, dy = -0.4 * curl, curl.copy()
    shade = np.zeros((h, w), np.float32)
    for frac, facet in ((1 / 3, 1.0), (2 / 3, -1.0)):
        crease = frac * h + rng.uniform(-10, 10) + rng.uniform(-0.012, 0.012) * (xs - w / 2)
        d = ys - crease
        dy += 2.0 * np.tanh(d / 25)  # the paper steps slightly across a crease
        shade += facet * 14 * np.sign(d) * np.exp(-np.abs(d) / 60)  # facets catch light unevenly
        shade -= 30 * np.exp(-((d / 2.2) ** 2))  # the crease line itself
        shade += 12 * np.exp(-(((d - 4) / 3) ** 2))  # and its lit edge
    wrinkles = cv2.resize(rng.normal(0, 1, (9, 7)).astype(np.float32), (w, h), cv2.INTER_CUBIC)
    shade += 7 * wrinkles
    dx += 1.5 * wrinkles
    bent = cv2.remap(
        doc, xs + dx, ys + dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0
    )
    return np.clip(bent.astype(np.float32) + shade[..., None], 0, 255).astype(np.uint8)


def _coffee_ring(doc: np.ndarray, rng: np.random.Generator, centre, radius) -> np.ndarray:
    h, w = doc.shape[:2]
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.hypot(xs - centre[0], ys - centre[1]) + 4 * cv2.resize(
        rng.normal(0, 1, (12, 12)).astype(np.float32), (w, h)
    )
    ring = 0.22 * np.exp(-(((r - radius) / 5) ** 2)) + 0.05 * (r < radius)
    tint = np.array([0.62, 0.42, 0.25], np.float32)  # RGB share kept where coffee dried
    stain = 1 - ring[..., None] * (1 - tint)
    return (doc.astype(np.float32) * stain).astype(np.uint8)


def _desk(rng: np.random.Generator, size: tuple[int, int]) -> np.ndarray:
    """Wood grain: long streaks along x, knots of colour, fine grain noise."""
    w, h = size
    streaks = cv2.resize(rng.normal(0, 1, (60, 6)).astype(np.float32), (w, h), cv2.INTER_CUBIC)
    blotch = cv2.resize(rng.normal(0, 1, (8, 6)).astype(np.float32), (w, h), cv2.INTER_CUBIC)
    grain = rng.normal(0, 5, (h, w)).astype(np.float32)
    base = np.array([96, 66, 44], np.float32)
    tone = 14 * streaks + 16 * blotch + grain
    return np.clip(base + tone[..., None] * np.array([1.0, 0.8, 0.6]), 0, 255).astype(np.uint8)


def _paste(canvas: np.ndarray, layer: np.ndarray, quad, size, soft: int = 5) -> np.ndarray:
    """Warp `layer` onto `quad` in `canvas` with a softened edge."""
    h, w = layer.shape[:2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    matrix = cv2.getPerspectiveTransform(src, np.float32(quad))
    warped = cv2.warpPerspective(layer, matrix, size)
    mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), matrix, size)
    mask = cv2.GaussianBlur(mask, (soft, soft), 0)[..., None] / 255.0
    return (warped * mask + canvas * (1 - mask)).astype(np.uint8)


def _drop_shadow(canvas: np.ndarray, quad, size, offset=(14, 18), strength=0.45) -> np.ndarray:
    mask = np.zeros(size[::-1], np.uint8)
    cv2.fillConvexPoly(mask, (np.float32(quad) + offset).astype(np.int32), 255)
    mask = cv2.GaussianBlur(mask, (61, 61), 0)[..., None] / 255.0
    return (canvas * (1 - strength * mask)).astype(np.uint8)


def _pen(canvas: np.ndarray, centre=(1585, 1500), length=640, angle=8.0) -> np.ndarray:
    """A ballpoint lying on the desk beside the page; `angle` is degrees from vertical."""
    axis = np.array([np.sin(np.radians(angle)), np.cos(np.radians(angle))])
    normal = np.array([axis[1], -axis[0]])
    c = np.array(centre, np.float64)
    top, bottom = c - axis * length / 2, c + axis * length / 2
    body = np.array(
        [top + normal * 17, top - normal * 17, bottom - normal * 17, bottom + normal * 17]
    )
    tip = np.array([bottom + normal * 14, bottom - normal * 14, bottom + axis * 55])
    layer = np.zeros_like(canvas)
    cv2.fillConvexPoly(layer, body.astype(np.int32), (22, 38, 92))
    cv2.fillConvexPoly(layer, tip.astype(np.int32), (186, 186, 192))
    glint = (top + normal * 7).astype(int), (bottom + normal * 7).astype(int)
    cv2.line(layer, tuple(glint[0]), tuple(glint[1]), (88, 116, 186), 4)
    mask = cv2.GaussianBlur((layer.sum(axis=2) > 0).astype(np.float32), (5, 5), 0)[..., None]
    shadowed = canvas * (
        1 - 0.35 * cv2.GaussianBlur(np.roll(mask, (12, 16), (0, 1)), (25, 25), 0)[..., None]
    )
    return (layer * mask + shadowed * (1 - mask)).astype(np.uint8)


def _thumb(canvas: np.ndarray, base, tip, radius: float = 64) -> np.ndarray:
    """The holder's thumb reaching in from the bottom of the frame to pin the page corner,
    as in most phone photos of a document: a shaded capsule with a nail and a soft shadow."""
    h, w = canvas.shape[:2]
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    b, t = np.array(base, np.float32), np.array(tip, np.float32)
    axis = (t - b) / np.linalg.norm(t - b)
    along = np.clip((xs - b[0]) * axis[0] + (ys - b[1]) * axis[1], 0, np.linalg.norm(t - b))
    across = (xs - b[0]) * -axis[1] + (ys - b[1]) * axis[0]
    dist = np.hypot(xs - (b[0] + along * axis[0]), ys - (b[1] + along * axis[1]))
    mask = cv2.GaussianBlur((dist < radius).astype(np.float32), (0, 0), 2.5)

    shadow = cv2.GaussianBlur(np.roll(mask, (22, 26), (0, 1)), (0, 0), 18)
    canvas = canvas * (1 - 0.45 * shadow[..., None])

    # Cylinder shading across the thumb, lit from the upper left.
    t_norm = np.clip(across / radius, -1, 1)
    light = 0.62 + 0.38 * np.sqrt(1 - t_norm**2) - 0.08 * t_norm
    skin = np.array([196, 138, 106], np.float32) * light[..., None]

    nail = np.zeros((h, w), np.float32)
    centre = t - axis * radius * 0.55
    angle = float(np.degrees(np.arctan2(axis[1], axis[0])))
    cv2.ellipse(nail, centre.astype(int).tolist(), (38, 30), angle, 0, 360, 1.0, -1)
    nail = cv2.GaussianBlur(nail, (0, 0), 2.0)[..., None]
    nail_colour = np.array([214, 168, 150], np.float32) * light[..., None]
    skin = skin * (1 - nail) + nail_colour * nail
    return np.clip(skin * mask[..., None] + canvas * (1 - mask[..., None]), 0, 255).astype(np.uint8)


def _paper(doc: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Printer toner softened a little and paper fibre texture; ink stays dark."""
    h, w = doc.shape[:2]
    soft = cv2.GaussianBlur(doc, (0, 0), 0.7).astype(np.float32)
    fibre = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 1.2)
    mottle = cv2.resize(rng.normal(0, 1, (30, 22)).astype(np.float32), (w, h), cv2.INTER_CUBIC)
    texture = 1 + 0.025 * fibre[..., None] + 0.012 * mottle[..., None]
    return np.clip(soft * texture, 0, 255).astype(np.uint8)


def _room_light(photo: np.ndarray, centre, falloff: float) -> np.ndarray:
    """Ceiling light: brighter near `centre`, dimmer away from it. Multiplicative, so ink and
    paper darken together and stay distinguishable, as with a real lamp."""
    h, w = photo.shape[:2]
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    d2 = ((xs - centre[0]) ** 2 + (ys - centre[1]) ** 2) / (2 * falloff**2)
    light = 0.68 + 0.38 * np.exp(-d2)
    return np.clip(photo * light[..., None], 0, 255).astype(np.uint8)


def _lens(photo: np.ndarray, k1: float = 0.035) -> np.ndarray:
    """Phone-lens barrel distortion: straight page edges bow outward slightly."""
    h, w = photo.shape[:2]
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    nx, ny = (xs - w / 2) / (w / 2), (ys - h / 2) / (h / 2)
    factor = 1 + k1 * (nx**2 + ny**2)
    return cv2.remap(
        photo,
        nx * factor * (w / 2) + w / 2,
        ny * factor * (h / 2) + h / 2,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def _camera(photo: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Focus falling off toward the far edge, warm white balance, sensor noise."""
    h, w = photo.shape[:2]
    soft = cv2.GaussianBlur(photo, (0, 0), 2.2)
    ys = np.mgrid[0:h, 0:w][0].astype(np.float32)
    depth = np.clip((h * 0.25 - ys) / (h * 0.25), 0, 1)[..., None]  # the top edge was farther
    focused = photo * (1 - depth) + soft * depth
    warm = focused * np.array([1.04, 1.0, 0.9], np.float32)
    luma_noise = rng.normal(0, 4.5, (h, w, 1))
    chroma_noise = cv2.GaussianBlur(rng.normal(0, 3.0, (h, w, 3)).astype(np.float32), (3, 3), 0)
    return np.clip(warm + luma_noise + chroma_noise, 0, 255).astype(np.uint8)


def _cast_shadow(photo: np.ndarray, rng: np.random.Generator, strength: float = 0.32):
    """The photographer's arm shading the left of the frame. Multiplicative like the room
    light; Augraphy's ShadowCast and Jpeg wash colour out (skin turned grey-white)."""
    h, w = photo.shape[:2]
    top, bottom = rng.uniform(0.15, 0.25) * h, rng.uniform(0.75, 0.9) * h
    reach = rng.uniform(0.3, 0.4) * w
    poly = np.array(
        [
            [0, top],
            [reach * 0.7, top + 0.1 * h],
            [reach, 0.55 * h],
            [reach * 0.8, bottom],
            [0, bottom],
        ]
    )
    mask = np.zeros((h, w), np.float32)
    cv2.fillPoly(mask, [poly.astype(np.int32)], 1.0)
    mask = cv2.GaussianBlur(mask, (0, 0), 70)
    return np.clip(photo * (1 - strength * mask)[..., None], 0, 255).astype(np.uint8)


def _jpeg(photo: np.ndarray, quality: int) -> np.ndarray:
    """A real JPEG round trip, as the phone camera saves it."""
    ok, buf = cv2.imencode(".jpg", photo[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])
    assert ok
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)[..., ::-1].copy()


def photograph(image: Image.Image, seed: int) -> Image.Image:
    """A phone photo of a folded paper estimate held on a desk, under room light."""
    rng = np.random.default_rng(seed)
    doc = np.array(image)
    h, w = doc.shape[:2]
    size = (1700, 2200)

    doc = _paper(doc, rng)
    doc = _coffee_ring(doc, rng, centre=(w - 210, h - 120), radius=105)
    doc = _fold_and_curl(doc, rng)

    canvas = _desk(rng, size)
    under = [[330, 90], [1640, 40], [1690, 1350], [380, 1420]]  # an older sheet underneath
    canvas = _drop_shadow(canvas, under, size, strength=0.3)
    canvas = _paste(canvas, np.full((10, 10, 3), (226, 224, 214), np.uint8), under, size)
    page = [[215, 250], [1410, 315], [1465, 1950], [150, 1885]]
    canvas = _drop_shadow(canvas, page, size)
    canvas = _paste(canvas, doc, page, size)
    canvas = _pen(canvas)
    canvas = _thumb(canvas, base=(150, 2300), tip=(285, 1835))
    photo = _lens(canvas)

    photo = _room_light(photo, centre=(1150, 420), falloff=1100)
    photo = _cast_shadow(photo, rng)
    photo = _camera(photo, rng)
    return Image.fromarray(_jpeg(photo, quality=76))


# --------------------------------------------------------------------------------------
# MRI report: a minimal text-layer PDF (Helvetica, WinAnsi), so pypdf can read it back
# --------------------------------------------------------------------------------------


def _pdf_escape(s: str) -> str:
    return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _wrap(s: str, width: int) -> list[str]:
    words, lines, current = s.split(), [], ""
    for word in words:
        if current and len(current) + 1 + len(word) > width:
            lines.append(current)
            current = word
        else:
            current = f"{current} {word}".strip()
    return [*lines, current] if current else lines


class PdfPage:
    def __init__(self) -> None:
        self.ops: list[str] = []
        self.y = 800.0

    def text(self, s: str, *, x=56.0, size=10.0, bold=False, gap=None) -> None:
        face = "F2" if bold else "F1"
        self.ops.append(f"BT /{face} {size} Tf {x:.1f} {self.y:.1f} Td ({_pdf_escape(s)}) Tj ET")
        self.y -= gap if gap is not None else size * 1.45

    def para(self, s: str, *, x=56.0, size=10.0, width=96, bold=False) -> None:
        for line in _wrap(s, width):
            self.text(line, x=x, size=size, bold=bold)

    def rule(self, gap=10.0) -> None:
        self.ops.append(f"0.6 w 56 {self.y + 6:.1f} m 539 {self.y + 6:.1f} l S")
        self.y -= gap

    def space(self, points: float) -> None:
        self.y -= points


def write_pdf(pages: list[PdfPage], path: Path, title: str) -> None:
    objects: list[bytes] = []

    def add(body: str | bytes) -> int:
        objects.append(body.encode("latin-1") if isinstance(body, str) else body)
        return len(objects)

    catalog = add("")  # placeholder, filled once the page tree exists
    pages_id = add("")
    f1 = add("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>")
    f2 = add(
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>"
    )
    kids = []
    for page in pages:
        stream = "\n".join(page.ops).encode("latin-1")
        content = add(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")
        kids.append(
            add(
                f"<< /Type /Page /Parent {pages_id} 0 R /MediaBox [0 0 595 842] "
                f"/Resources << /Font << /F1 {f1} 0 R /F2 {f2} 0 R >> >> "
                f"/Contents {content} 0 R >>"
            )
        )
    objects[catalog - 1] = f"<< /Type /Catalog /Pages {pages_id} 0 R >>".encode()
    refs = " ".join(f"{k} 0 R" for k in kids)
    objects[pages_id - 1] = f"<< /Type /Pages /Kids [{refs}] /Count {len(kids)} >>".encode()
    info = add(f"<< /Title ({_pdf_escape(title)}) /Producer (DuCO synthetic inputs) >>")

    out, offsets = bytearray(b"%PDF-1.4\n"), []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % number + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root {catalog} 0 R /Info {info} 0 R >>\n"
        f"startxref\n{xref}\n%%EOF\n"
    ).encode()
    path.write_bytes(bytes(out))


def _mri_header(page: PdfPage, page_no: int) -> None:
    page.text("Harbourline Diagnostics - MRI & CT Centre", size=15, bold=True, gap=18)
    page.text("22 Linking Road, Santacruz (W), Mumbai 400054  |  NABL / AERB registered", size=8.5)
    page.rule(gap=14)
    page.text(
        f"MRI REPORT                                                  Page {page_no} of 2",
        size=11,
        bold=True,
        gap=18,
    )


def build_mri_pages() -> list[PdfPage]:
    p1 = PdfPage()
    _mri_header(p1, 1)
    for label, value in [
        ("Patient", "Aarav Sen                        Age / Sex: 35 / M"),
        ("Patient ID", "HD-MR-2026-55412             Referred by: Dr. Rohan Mehta, MS (Ortho)"),
        ("Date of scan", "12/11/2026                         Reported: 12/11/2026"),
        ("Study", "MRI RIGHT KNEE (non-contrast), 3.0 T"),
    ]:
        p1.text(f"{label}:", size=10, bold=True, gap=0)
        p1.text(value, x=150, size=10)
    p1.rule(gap=16)
    p1.text("CLINICAL HISTORY", bold=True, size=10.5)
    p1.para(
        "Twisting injury to the right knee while playing football on 08/11/2026. Pain, "
        "swelling and episodes of giving way since the injury."
    )
    p1.space(8)
    p1.text("TECHNIQUE", bold=True, size=10.5)
    p1.para(
        "Multiplanar multisequence MR imaging of the right knee (PD fat-saturated, T1 and T2 "
        "weighted) without intravenous contrast."
    )
    p1.space(8)
    p1.text("FINDINGS", bold=True, size=10.5)
    findings = [
        ("Anterior cruciate ligament", MRI_FINDINGS["acl"]),
        ("Posterior cruciate ligament", "Intact, normal signal and course."),
        ("Medial meniscus", MRI_FINDINGS["medial_meniscus"]),
        ("Lateral meniscus", "Intact. No tear."),
        ("Collateral ligaments", "Medial and lateral collateral ligaments are intact."),
        (
            "Bones",
            "Bone marrow contusions in the lateral femoral condyle and posterolateral tibial "
            "plateau, consistent with a pivot-shift mechanism. No fracture.",
        ),
        ("Joint", "Moderate joint effusion. Articular cartilage is preserved."),
        ("Extensor mechanism", "Quadriceps and patellar tendons are intact."),
    ]
    for label, text in findings:
        p1.space(4)
        p1.text(f"{label}:", bold=True, size=10)
        p1.para(text, x=72, width=92)

    p2 = PdfPage()
    _mri_header(p2, 2)
    p2.text(
        "Patient: Aarav Sen   |   Patient ID: HD-MR-2026-55412   |   Study: MRI RIGHT KNEE", size=9
    )
    p2.rule(gap=16)
    p2.text("IMPRESSION", bold=True, size=11)
    for i, item in enumerate(MRI_IMPRESSION, start=1):
        p2.para(f"{i}. {item}", x=62, width=94, size=10.5)
        p2.space(2)
    p2.space(10)
    p2.text("ADVICE", bold=True, size=10.5)
    p2.para("Clinical and orthopaedic correlation.")
    p2.space(40)
    p2.text("Dr. Kavita Rao, MD (Radiodiagnosis)", bold=True)
    p2.text("Consultant Radiologist, Reg. No. MMC-2011/04/1877 (fictional)")
    p2.space(10)
    p2.text("This report is electronically signed. Images are available on request.", size=8.5)
    return [p1, p2]


# --------------------------------------------------------------------------------------


def generate(out: Path, seed: int = SEED) -> dict[str, Path]:
    random.seed(seed)
    np.random.seed(seed)
    cv2.setRNGSeed(seed)
    out.mkdir(parents=True, exist_ok=True)
    paths = {
        "pt_invoice": out / "pt_invoice.png",
        "mri_report": out / "mri_report.pdf",
        "surgeon_estimate": out / "surgeon_estimate.jpg",
        "voice_transcript": out / "voice_transcript.txt",
    }
    scan(render_pt_invoice(), seed).save(paths["pt_invoice"], optimize=True)
    photograph(render_estimate(), seed + 1).save(paths["surgeon_estimate"], quality=88)
    write_pdf(build_mri_pages(), paths["mri_report"], "MRI Right Knee - Aarav Sen")
    paths["voice_transcript"].write_text(TRANSCRIPT, encoding="utf-8")
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path(__file__).parent.parent / "inputs")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    for kind, path in generate(args.out, args.seed).items():
        print(f"{kind:<18} {path}  ({path.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
