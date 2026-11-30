"""Export the agent's primary output (answer + references) to a PDF.

The exported document is a clean, printable copy of what the user sees:
the query, the answer body, and the References section. It is intentionally
markdown-lite: headings, bullet lists, bold/italic/code and ``[n](url)``
links are rendered; anything else is emitted as plain text.
"""

from __future__ import annotations

import html
import re
from datetime import date
from io import BytesIO

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfgen import canvas as pdf_canvas
from reportlab.platypus import (
    HRFlowable,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
)

NAVY = HexColor("#1b3a5c")
GOLD = HexColor("#c9a227")
GRAY = HexColor("#5b6770")
LIGHT = HexColor("#eef1f5")

REFERENCES_RE = re.compile(
    r"(?im)^[ \t]*(?:#{1,6}[ \t]*)?\*{0,2}references\*{0,2}[ \t]*:?"
)
ARXIV_RE = re.compile(r"arXiv:([\w./-]+)", re.IGNORECASE)

PAGE_MARGIN = 0.85 * inch


class _NumberedCanvas(pdf_canvas.Canvas):
    """Canvas that draws a footer with page numbers after the doc is built."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_states = []

    def showPage(self):
        self._saved_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        total = len(self._saved_states)
        for state in self._saved_states:
            self.__dict__.update(state)
            self._draw_footer(total)
            super().showPage()
        super().save()

    def _draw_footer(self, total: int):
        width, _ = letter
        self.saveState()
        self.setStrokeColor(GOLD)
        self.setLineWidth(0.75)
        self.line(PAGE_MARGIN, 0.62 * inch, width - PAGE_MARGIN, 0.62 * inch)
        self.setFont("Helvetica", 7.5)
        self.setFillColor(GRAY)
        self.drawString(PAGE_MARGIN, 0.45 * inch, "Academic Research Assistant")
        self.drawRightString(
            width - PAGE_MARGIN,
            0.45 * inch,
            f"Page {self._pageNumber} of {total}",
        )
        self.restoreState()


def _inline_markup(text: str) -> str:
    """Convert markdown-ish inline syntax to reportlab paragraph markup."""
    text = html.escape(text, quote=False)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"(?<![\w*])\*([^*\n]+?)\*(?![\w*])", r"<i>\1</i>", text)
    text = re.sub(r"`([^`]+?)`", r'<font face="Courier">\1</font>', text)
    text = re.sub(
        r"\[(\d+)\]\((https?://[^)\s]+)\)",
        r'<a href="\2">[\1]</a>',
        text,
    )
    return text


def _blocks(text: str):
    """Split an answer into (kind, content) blocks.

    Kinds: ``h`` (heading), ``bullets`` (list of items), ``p`` (paragraph).
    """
    blocks = []
    bullets: list[str] = []

    def flush_bullets():
        if bullets:
            blocks.append(("bullets", list(bullets)))
            bullets.clear()

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            flush_bullets()
            continue
        heading = re.match(r"^(#{1,4})\s+(.*)$", line)
        bullet = re.match(r"^[-*]\s+(.*)$", line)
        if heading:
            flush_bullets()
            blocks.append(("h", heading.group(2).strip()))
        elif bullet:
            bullets.append(bullet.group(1).strip())
        else:
            flush_bullets()
            blocks.append(("p", line))
    flush_bullets()
    return blocks


def _reference_line(line: str) -> str:
    """Render one References entry with a clickable arXiv link."""
    text = _inline_markup(line.strip())
    text = ARXIV_RE.sub(
        lambda m: f'<a href="https://arxiv.org/abs/{m.group(1)}">arXiv:{m.group(1)}</a>',
        text,
    )
    return text


def _scores_line(scores: dict | None) -> str | None:
    if not scores:
        return None
    parts = []
    for key, label in (
        ("correctness", "correctness"),
        ("faithfulness", "faithfulness"),
        ("relevance", "relevance"),
        ("citation_accuracy", "citations"),
    ):
        value = scores.get(key)
        if isinstance(value, (int, float)):
            parts.append(f"{label} {value}/5")
    average = scores.get("average")
    if isinstance(average, (int, float)):
        parts.append(f"avg {average:.2f}/5")
    if not parts:
        return None
    verdict = "PASS" if scores.get("passed") else "FLAGGED"
    return f"Judge: {' · '.join(parts)} — {verdict}"


def pdf_filename_for(query: str) -> str:
    """Short, filesystem-safe slug for the downloaded PDF."""
    slug = re.sub(r"[^a-z0-9]+", "-", (query or "").casefold()).strip("-")
    words = slug.split("-")[:8]
    slug = "-".join(words) or "research-answer"
    return f"{slug[:64].strip('-')}.pdf"


def build_answer_pdf(
    query: str,
    answer: str,
    scores: dict | None = None,
    generated_at: str | None = None,
) -> bytes:
    """Build a PDF of the answer and its References section.

    ``query`` is the user question, ``answer`` the full agent answer (including
    its References section), ``scores`` an optional judge-scores dict, and
    ``generated_at`` an optional display date (defaults to today).
    """
    generated_at = generated_at or date.today().isoformat()

    reference = REFERENCES_RE.search(answer)
    body_text = answer[: reference.start()].strip() if reference else answer.strip()
    refs_text = answer[reference.start():].strip() if reference else ""

    # Styles
    styles = {
        "doc_kicker": ParagraphStyle(
            "doc_kicker",
            fontName="Helvetica-Bold",
            fontSize=8,
            leading=11,
            textColor=GOLD,
            spaceAfter=6,
        ),
        "doc_title": ParagraphStyle(
            "doc_title",
            fontName="Helvetica-Bold",
            fontSize=19,
            leading=24,
            textColor=NAVY,
            spaceAfter=8,
        ),
        "doc_meta": ParagraphStyle(
            "doc_meta",
            fontName="Helvetica",
            fontSize=8.5,
            leading=13,
            textColor=GRAY,
        ),
        "heading": ParagraphStyle(
            "heading",
            fontName="Helvetica-Bold",
            fontSize=12,
            leading=16,
            textColor=NAVY,
            spaceBefore=10,
            spaceAfter=4,
        ),
        "body": ParagraphStyle(
            "body",
            fontName="Helvetica",
            fontSize=10.5,
            leading=15,
            textColor=HexColor("#24292e"),
            spaceAfter=7,
            alignment=0,
        ),
        "bullet": ParagraphStyle(
            "bullet",
            parent=ParagraphStyle("bullet_base", fontName="Helvetica", fontSize=10.5, leading=15),
            leftIndent=20,
            bulletIndent=6,
            spaceAfter=3,
            textColor=HexColor("#24292e"),
        ),
        "refs_heading": ParagraphStyle(
            "refs_heading",
            fontName="Helvetica-Bold",
            fontSize=12,
            leading=16,
            textColor=NAVY,
            spaceBefore=16,
            spaceAfter=6,
        ),
        "ref": ParagraphStyle(
            "ref",
            fontName="Helvetica",
            fontSize=9,
            leading=13,
            textColor=HexColor("#24292e"),
            leftIndent=14,
            firstLineIndent=-14,
            spaceAfter=4,
        ),
        "ref_note": ParagraphStyle(
            "ref_note",
            fontName="Helvetica-Oblique",
            fontSize=8,
            leading=11,
            textColor=GRAY,
            spaceBefore=4,
        ),
    }

    def p(text, style):
        return Paragraph(_inline_markup(text), styles[style])

    story = []

    # Masthead
    story.append(Paragraph("ACADEMIC RESEARCH ASSISTANT", styles["doc_kicker"]))
    story.append(Paragraph(_inline_markup(query.strip() or "Research answer"), styles["doc_title"]))
    meta_parts = [f"Generated {generated_at}"]
    scores_line = _scores_line(scores)
    if scores_line:
        meta_parts.append(scores_line)
    story.append(Paragraph(html.escape(" · ".join(meta_parts)), styles["doc_meta"]))
    story.append(Spacer(1, 10))
    story.append(HRFlowable(width="100%", thickness=2, color=GOLD, spaceAfter=14))

    # Answer body
    for kind, content in _blocks(body_text):
        if kind == "h":
            story.append(Paragraph(_inline_markup(content), styles["heading"]))
        elif kind == "bullets":
            for item in content:
                story.append(
                    Paragraph(f"<bullet>•</bullet>{_inline_markup(item)}", styles["bullet"])
                )
        else:
            story.append(Paragraph(_inline_markup(content), styles["body"]))

    # References
    if refs_text:
        ref_lines = [
            line.strip()
            for line in refs_text.splitlines()
            if line.strip() and not REFERENCES_RE.match(line.strip())
        ]
        if ref_lines:
            story.append(Paragraph("References", styles["refs_heading"]))
            for line in ref_lines:
                story.append(Paragraph(_reference_line(line), styles["ref"]))
        else:
            story.append(Paragraph("References", styles["refs_heading"]))
            story.append(
                Paragraph("No reference entries found in the answer.", styles["ref_note"])
            )

    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        leftMargin=PAGE_MARGIN,
        rightMargin=PAGE_MARGIN,
        topMargin=0.75 * inch,
        bottomMargin=0.85 * inch,
        title="Academic Research Assistant — Research Answer",
        author="Academic Research Assistant",
    )
    doc.build(story, canvasmaker=_NumberedCanvas)
    return buffer.getvalue()
