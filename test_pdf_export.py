"""Tests for the PDF export module (no API calls)."""

from __future__ import annotations

import io

from pypdf import PdfReader

from pdf_export import build_answer_pdf, pdf_filename_for

ANSWER = (
    "**Transformers** dominate modern NLP [1].\n\n"
    "- Self-attention scales quadratically\n"
    "- RNNs are sequential\n\n"
    "### Why it matters\n"
    "The original paper changed the field [1][2].\n\n"
    "References\n"
    "[1] A. Author (2017). Attention Is All You Need. arXiv:1706.03762\n"
    "[2] B. Author (2018). Some Other Work. arXiv:1803.01234"
)


def _pdf_text(pdf_bytes: bytes) -> str:
    reader = PdfReader(io.BytesIO(pdf_bytes))
    return "\n".join(page.extract_text() for page in reader.pages)


def test_pdf_builds_and_contains_answer_and_references():
    pdf = build_answer_pdf(
        "What changed in NLP?",
        ANSWER,
        {"correctness": 5, "average": 4.5, "passed": True},
        generated_at="2026-11-26",
    )
    assert pdf.startswith(b"%PDF")
    text = _pdf_text(pdf)
    assert "What changed in NLP?" in text
    assert "Self-attention scales quadratically" in text
    assert "Attention Is All You Need" in text
    assert "1706.03762" in text
    assert "Page 1 of 1" in text


def test_pdf_without_references_section_still_builds():
    pdf = build_answer_pdf("A question?", "A short answer with no references.")
    assert pdf.startswith(b"%PDF")
    text = _pdf_text(pdf)
    assert "A short answer with no references." in text


def test_pdf_marks_flagged_scores():
    pdf = build_answer_pdf(
        "Q?",
        ANSWER,
        {"correctness": 2, "average": 2.5, "passed": False},
    )
    text = _pdf_text(pdf)
    assert "FLAGGED" in text


def test_filename_slug_is_safe_and_short():
    name = pdf_filename_for("What changed in NLP? (Really?)")
    assert name.endswith(".pdf")
    assert " " not in name
    assert all(c.isalnum() or c == "-" for c in name.removesuffix(".pdf"))
    assert len(name) <= 70


def test_filename_slug_handles_empty_query():
    assert pdf_filename_for("") == "research-answer.pdf"
