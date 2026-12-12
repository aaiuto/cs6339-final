"""Extract text from academic PDFs and split it into retrieval chunks.

Extraction uses pypdf and degrades gracefully: papers with tables or special
layouts may produce garbled text, so callers can fall back to the abstract.
Chunking prefers section boundaries (headings like "3.2 Method") and falls
back to a sliding character window with overlap.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

DEFAULT_MAX_CHARS = 1500
DEFAULT_OVERLAP = 200

_KNOWN_HEADINGS = {
    "abstract",
    "1. introduction",
    "introduction",
    "conclusion",
    "conclusions",
    "discussion",
    "related work",
    "acknowledgments",
    "acknowledgements",
    "references",
    "appendix",
}

# Matches numbered headings such as "3 Method" or "3.2.1 Details" followed by
# a short title-cased line of plausible heading length.
_NUMBERED_HEADING = re.compile(
    r"^\s*\d{1,2}(?:\.\d{1,2}){0,2}\.?\s+[A-Z][A-Za-z0-9 .&/'()-]{2,70}\s*$"
)


def _sanitize(text: str) -> str:
    """Replace lone surrogates with U+FFFD.

    pypdf can emit lone surrogate code points (U+D800-U+DFFF) when a PDF's
    font encodings are broken (it fails to recombine surrogate pairs). Such
    code points are `str` in Python but cannot be UTF-8 encoded, so
    downstream tokenizers (sentence-transformers' Rust tokenizer) reject
    them with "TextEncodeInput must be ...". Sanitize at extraction time so
    every consumer (Chroma documents, BM25, embedders) sees clean text.
    """
    return "".join(
        c if not 0xD800 <= ord(c) <= 0xDFFF else "\ufffd" for c in text
    )


def extract_text(pdf_path: str | Path) -> str:
    """Return the concatenated text of all pages in a PDF file."""
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")
    reader = PdfReader(str(path))
    pages = []
    for page in reader.pages:
        try:
            text = page.extract_text() or ""
        except Exception:
            # Degrade gracefully: one pathological page (pypdf token limits,
            # broken content streams) must not kill the whole paper; callers
            # fall back to the abstract for garbled or empty extractions.
            continue
        if text.strip():
            pages.append(text)
    return _sanitize("\n\n".join(pages))


def _is_heading(line: str) -> bool:
    """Heuristic: short, capitalized or numbered lines are section headings."""
    stripped = line.strip()
    if not stripped or len(stripped) > 80:
        return False
    if stripped.casefold() in _KNOWN_HEADINGS:
        return True
    if _NUMBERED_HEADING.match(stripped):
        return True
    # Heading-like: all words start with capitals, no sentence-ending period.
    words = stripped.split()
    return (
        2 <= len(words) <= 12
        and not stripped.endswith(".")
        and all(word[0].isupper() for word in words if word)
    )


def chunk_text(
    text: str,
    max_chars: int = DEFAULT_MAX_CHARS,
    overlap: int = DEFAULT_OVERLAP,
) -> list["Chunk"]:
    """Split paper text into chunks, starting a new chunk at each heading.

    When a chunk grows past ``max_chars`` it is closed (after emitting an
    ``overlap``-character tail on the next chunk) so that sentences straddling
    the boundary remain retrievable in both neighbors.
    """
    if not text.strip():
        return []

    chunks: list[Chunk] = []
    current_section = "body"
    current_parts: list[str] = []
    current_len = 0

    def flush() -> None:
        """Emit the accumulated chunk under the current section label."""
        nonlocal current_parts, current_len
        joined = " ".join(p for p in current_parts if p).strip()
        if joined:
            chunks.append(Chunk(text=joined, section=current_section))
        current_parts = []
        current_len = 0

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if _is_heading(line):
            flush()  # heading labels the *next* chunk, not the previous one
            current_section = line
            continue
        if len(line) > max_chars:
            # PDF extraction can produce giant unbroken lines (tables, equations);
            # window them so no single chunk exceeds the size budget.
            flush()
            step = max(1, max_chars - overlap)
            for position in range(0, len(line), step):
                current_parts.append(line[position : position + max_chars])
                flush()
            continue
        if current_len + len(line) + 1 > max_chars and current_parts:
            tail = " ".join(current_parts)[-overlap:]
            flush()
            current_parts = [tail, line]
            current_len = len(tail) + len(line) + 1
        else:
            current_parts.append(line)
            current_len += len(line) + 1

    flush()
    return chunks


@dataclass(frozen=True)
class Chunk:
    """One piece of paper text with the section heading it appeared under."""

    text: str
    section: str
