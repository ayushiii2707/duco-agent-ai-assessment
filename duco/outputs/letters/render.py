"""Letters to HTML (always) and PDF (WeasyPrint, when its system libraries are present).

Section bodies use a small plain-text convention from the drafter: "- " items (indented two
spaces to nest), "> " verbatim quotes, blank lines between paragraphs. Everything is escaped;
a letter can never inject markup.
"""

from pathlib import Path

from jinja2 import Environment
from markupsafe import Markup, escape

from duco.config import REPO_ROOT, get_settings
from duco.schemas import OutputArtifact, PreAuthLetter

_PAGE = """\
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{{ heading }}</title>
<style>
  @page { size: A4; margin: 18mm 16mm 20mm;
          @bottom-center { content: "{{ letter.policy_id }} · {{ letter.claim_id }} · page "
                                    counter(page) " of " counter(pages);
                           font-size: 8pt; color: #666; } }
  body { font-family: "Noto Sans", Inter, "Segoe UI", Arial, sans-serif; color: #191919;
         font-size: 10.5pt; line-height: 1.45; max-width: 820px; margin: 24px auto; }
  header { border-bottom: 2px solid #191919; padding-bottom: 8px; margin-bottom: 14px; }
  header .hospital { font-size: 15pt; font-weight: 700; }
  header .meta { color: #666; font-size: 9pt; }
  .status { float: right; border: 1px solid #191919; border-radius: 4px; padding: 2px 8px;
            font-size: 8.5pt; font-weight: 600; letter-spacing: .04em; }
  h1 { font-size: 13pt; margin: 6px 0 2px; }
  h2 { font-size: 10.5pt; text-transform: uppercase; letter-spacing: .05em; color: #444;
       border-bottom: 1px solid #e0e0e0; padding-bottom: 2px; margin: 16px 0 6px; }
  section { break-inside: avoid; }
  p { margin: 4px 0; }
  ul { margin: 2px 0 2px 18px; padding: 0; }
  blockquote { margin: 4px 0 4px 6px; padding: 2px 10px; border-left: 3px solid #9a9a9a;
               font-style: italic; }
  .placeholder { background: #fff4d6; }
  footer { margin-top: 18px; color: #666; font-size: 8.5pt; }
</style>
</head>
<body>
<header>
  <span class="status">{{ letter.status.value | upper | replace("_", " ") }}</span>
  <div class="hospital">{{ hospital }}</div>
  <div class="meta">Pre-authorization file {{ letter.claim_id }} · {{ letter.policy_id }}</div>
  <h1>{{ heading }}</h1>
</header>
{% for section in sections %}
<section id="{{ section.key }}">
  <h2>{{ section.title }}</h2>
  {{ section.html }}
</section>
{% endfor %}
<footer>Drafted by DuCO-Agent from validated case data. Not submitted to any insurer.</footer>
</body>
</html>
"""


def _inline(text: str) -> Markup:
    """Escape, then highlight [placeholders] so the surgeon sees what is left to complete."""
    out, rest = [], text
    while "[" in rest and "]" in rest[rest.index("[") :]:
        start = rest.index("[")
        end = rest.index("]", start) + 1
        out += [escape(rest[:start]), Markup('<span class="placeholder">')]
        out += [escape(rest[start:end]), Markup("</span>")]
        rest = rest[end:]
    out.append(escape(rest))
    return Markup("").join(out)


def body_html(body: str) -> Markup:
    html: list[Markup] = []
    depth = 0
    for raw in body.splitlines():
        stripped = raw.lstrip(" ")
        level = (len(raw) - len(stripped)) // 2 + 1 if stripped.startswith("- ") else 0
        while depth > level:
            html.append(Markup("</ul>"))
            depth -= 1
        if level:
            while depth < level:
                html.append(Markup("<ul>"))
                depth += 1
            html.append(Markup("<li>") + _inline(stripped[2:]) + Markup("</li>"))
        elif stripped.startswith("> "):
            html.append(Markup("<blockquote>") + _inline(stripped[2:]) + Markup("</blockquote>"))
        elif stripped:
            html.append(Markup("<p>") + _inline(stripped) + Markup("</p>"))
    html.extend(Markup("</ul>") for _ in range(depth))
    return Markup("\n").join(html)


def render_html(letter: PreAuthLetter, *, hospital: str = "") -> str:
    request = next((s.body for s in letter.sections if s.key == "request"), "")
    subject = next(
        (line[len("Subject: ") :] for line in request.splitlines() if line.startswith("Subject: ")),
        f"Pre-authorization: {letter.claim_id}",
    )
    sections = [
        {"key": s.key, "title": s.title, "html": body_html(s.body)} for s in letter.sections
    ]
    env = Environment(autoescape=True, trim_blocks=True, lstrip_blocks=True)
    return env.from_string(_PAGE).render(
        letter=letter, heading=subject, hospital=hospital, sections=sections
    )


def _shown(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def write_letter(
    letter: PreAuthLetter, out_dir: Path, *, hospital: str = "", pdf: bool = True
) -> tuple[PreAuthLetter, list[OutputArtifact], list[str]]:
    """Write the letter; returns it with `pdf_path` set when a PDF was made, plus notes."""
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"preauth_{letter.claim_id}_{letter.policy_id}".lower()
    html_path = out_dir / f"{stem}.html"
    html = render_html(letter, hospital=hospital)
    html_path.write_text(html, encoding="utf-8")
    artifacts = [
        OutputArtifact(
            kind="letter_html",
            path=_shown(html_path),
            description=f"Pre-auth letter to {letter.policy_id}",
        )
    ]
    notes: list[str] = []
    if not pdf:
        return letter, artifacts, notes
    pdf_path = out_dir / f"{stem}.pdf"
    if not get_settings().letter_pdf:
        notes.append(f"{pdf_path.name} skipped: letter PDFs are turned off (DUCO_LETTER_PDF=0)")
        return letter, artifacts, notes
    try:
        from weasyprint import HTML  # needs Pango; imported late so HTML works without it

        HTML(string=html, base_url=str(out_dir)).write_pdf(pdf_path)
    except (ImportError, OSError) as exc:
        notes.append(f"{pdf_path.name} skipped: {type(exc).__name__}: {exc}"[:200])
        return letter, artifacts, notes
    artifacts.append(
        OutputArtifact(
            kind="letter_pdf",
            path=_shown(pdf_path),
            description=f"Pre-auth letter to {letter.policy_id} (PDF)",
        )
    )
    return letter.model_copy(update={"pdf_path": _shown(pdf_path)}), artifacts, notes
