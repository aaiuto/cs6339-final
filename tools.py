"""Tool definitions exposed to the research agent.

Each tool wraps one capability from the proposal's Tools layer (arXiv search,
paper retrieval + PDF indexing, local library search, OpenAlex citation
lookup) and returns plain text so the language model can read it directly.
"""

from __future__ import annotations

import functools
import os
import re
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import requests

from arxiv_api import ArxivClient, ArxivPaper, normalize_arxiv_id
from pdf_extract import extract_text
from vector_store import PaperVectorStore, format_chunks

# OpenAlex resolves arXiv IDs directly (ARXIV:1706.03762) and exposes citing
# works through its filter API. Crossref cannot help here: arXiv DOIs are
# registered with DataCite, and neither registry returns a citing-paper list.
OPENALEX_WORK_URL = "https://api.openalex.org/works/ARXIV:{arxiv_id}"
OPENALEX_WORKS_URL = "https://api.openalex.org/works"
OPENALEX_USER_AGENT = "cs6339-research-assistant/1.0 (course project)"

RECENT_YEARS_WINDOW = 5
# "Most important / influential / landmark" questions need the historical
# record, not just whatever recent surveys happen to match the keywords.
HISTORICAL_TOPIC_RE = re.compile(
    r"(?i)\b(landmark|foundational|influential|seminal|most important|"
    r"paved the way|history of|major breakthrough|all time)\b"
)
LONG_WINDOW_RE = re.compile(r"(?i)\b(?:last|past|over|across)\s+(\d+)\s+years?\b")
DEFAULT_PDF_DIR = Path(__file__).with_name("data") / "pdfs"


@dataclass
class ResearchTools:
    """State shared by the tool callables: arXiv client and local library."""

    arxiv: ArxivClient
    library: PaperVectorStore
    pdf_dir: str | Path = DEFAULT_PDF_DIR
    recent_years: int = RECENT_YEARS_WINDOW


def _recent_cutoff(years: int) -> str:
    """Return an ISO date ``years`` back from today (Feb 29 safe)."""
    today = date.today()
    try:
        cutoff = today.replace(year=today.year - years)
    except ValueError:  # 29 February in a leap year
        cutoff = today.replace(year=today.year - years, day=28)
    return cutoff.isoformat()


def _format_paper(paper: ArxivPaper, index: int) -> str:
    authors = ", ".join(paper.authors[:8])
    if len(paper.authors) > 8:
        authors += " et al."
    return (
        f"{index}. {paper.title}\n"
        f"   arXiv ID: {paper.arxiv_id} | Published: {paper.published[:10]} | "
        f"Categories: {', '.join(paper.categories[:5])}\n"
        f"   Authors: {authors}\n"
        f"   Abstract: {paper.abstract}\n"
        f"   PDF: {paper.pdf_url}"
    )


# Per-run tool-call budget guard. Live runs observed stochastic tool-call
# loops (at temp>0) that burned the full 30-step recursion limit; this is a
# shape-agnostic backstop: past the limit, tools return a stop message
# instead of executing, so the agent converges on a final answer. The
# counter is module-level and reset by answer_query at the start of every
# run (the single entry point for CLI, UI, and tests), so agent reuse
# across queries cannot leak it. Not lock-protected: langgraph may run
# tools in parallel threads, and a rare undercount only delays the guard.
_TOOL_BUDGET = {"count": 0, "limit": 12}


def reset_tool_budget() -> None:
    """Reset the per-run tool-call counter (called by answer_query)."""
    _TOOL_BUDGET["count"] = 0


def _budget_guarded(fn, name: str):
    """Wrap a tool callable so calls past the per-run budget return a stop
    message instead of executing. functools.wraps keeps name, docstring,
    and signature intact, so LangChain's tool-schema inference is unchanged.
    """

    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        if _TOOL_BUDGET["count"] >= _TOOL_BUDGET["limit"]:
            return (
                f"STOP: the tool budget for this run is exhausted "
                f"({_TOOL_BUDGET['limit']} tool calls). Do not call any more "
                "tools — write your final answer now using the sources you "
                "already retrieved."
            )
        _TOOL_BUDGET["count"] += 1
        return fn(*args, **kwargs)

    return wrapped


def build_tools(tools: ResearchTools) -> list:
    """Create the six tool callables bound to the shared research state."""
    session = requests.Session()
    session.headers["User-Agent"] = OPENALEX_USER_AGENT

    def openalex_get(url: str, params: dict):
        request_params = dict(params)
        mailto = os.getenv("OPENALEX_MAILTO", "")  # read at call time, after load_dotenv()
        if mailto:
            request_params["mailto"] = mailto
        for _ in range(2):  # one retry for a transient rate limit
            try:
                response = session.get(url, params=request_params, timeout=30)
            except requests.RequestException as error:
                return None, f"OpenAlex request failed: {error}"
            if response.status_code != 429:
                return response, None
            time.sleep(5)
        return response, None

    def arxiv_id_of(item: dict) -> str:
        raw = (item.get("ids") or {}).get("arxiv", "")
        if not raw:
            return ""
        try:
            return normalize_arxiv_id(raw)
        except ValueError:
            return ""

    def dedupe_with_ids(items: list[dict]) -> list[dict]:
        """Collapse OpenAlex duplicate titles, preferring records with an ID."""
        by_title: dict[str, dict] = {}
        for item in items:
            title = (item.get("title") or "Unknown title").casefold()
            current = by_title.get(title)
            if current is None or (arxiv_id_of(item) and not arxiv_id_of(current)):
                by_title[title] = item
        return list(by_title.values())

    def search_arxiv(query: str, max_results: int = 10, include_older: bool = False) -> str:
        """Search the arXiv preprint server for papers matching a query.

        Use this first for most questions. ``query`` should be a few search
        words (for example "reinforcement learning robotics"): every word must
        appear somewhere in a paper's metadata. Returns paper titles, arXiv
        IDs, authors, dates, and abstracts. Results prefer the last 5 years;
        if nothing recent matches, older papers are returned instead and
        labelled as such. Historical or influence questions (e.g. "most
        important papers", "last 25 years") search all years from the start.
        Pass ``include_older=True`` to force that for any query.
        """
        window = LONG_WINDOW_RE.search(query)
        historical = bool(HISTORICAL_TOPIC_RE.search(query)) or (
            window is not None and int(window.group(1)) > tools.recent_years
        )
        explicitly_recent = re.search(r"(?i)\b(recent|latest)\b", query) and (
            window is None or int(window.group(1)) <= tools.recent_years
        )
        if explicitly_recent:
            historical = False
        since = None if include_older or historical else _recent_cutoff(tools.recent_years)
        search_query = query
        stats = None
        papers: list = []
        # Relax over-long queries at most twice: repeated empty searches were
        # burning most of the agent's small tool budget.
        for _ in range(3):
            previous_stats = getattr(tools.arxiv, "last_search_stats", None)
            try:
                papers = tools.arxiv.search(
                    search_query,
                    max_results=max_results,
                    since=since,
                    fallback_to_older=not include_older,
                )
            except Exception as error:  # surface a usable message to the agent
                return f"arXiv search failed: {error}"
            stats = getattr(tools.arxiv, "last_search_stats", None)
            if stats is previous_stats:  # fake clients may not report diagnostics
                stats = None
            raw_count = getattr(stats, "raw_count", 0)
            if papers or raw_count > 0:
                break
            words = search_query.split()
            if len(words) <= 2:
                break
            search_query = " ".join(words[:-1])
        cutoff = getattr(stats, "since", since)
        suffix = f" (searched as: {search_query})" if search_query != query else ""
        if not papers:
            if raw_count and cutoff:
                return (
                    f"arXiv found {raw_count} papers for '{query}', but all were published "
                    f"before {cutoff}. Retry with include_older=True if those older "
                    f"papers are relevant.{suffix}"
                )
            if raw_count == 0 and cutoff is None:
                return (
                    "No arXiv papers matched that query even without the recency filter. "
                    f"Try fewer keywords or different terms.{suffix}"
                )
            if raw_count == 0:
                return (
                    "No arXiv papers matched that query. Try fewer keywords or different "
                    f"terms — every word must appear in the title or abstract.{suffix}"
                )
            return f"No arXiv papers matched that query. Try broader or fewer keywords.{suffix}"
        header = f"Found {len(papers)} arXiv papers for: {query}{suffix}"
        if getattr(stats, "used_fallback", False):
            header += f" (no matches since {cutoff}; showing older papers instead)"
        return header + "\n\n" + "\n\n".join(_format_paper(p, i) for i, p in enumerate(papers, 1))

    def get_paper(arxiv_id: str) -> str:
        """Fetch full metadata and abstract for one paper by its arXiv ID.

        Use when you need the details of a specific paper already identified
        from a search. Accepts IDs like "1706.03762" or "arXiv:1706.03762v2".
        """
        try:
            paper = tools.arxiv.get_paper(arxiv_id)
        except (LookupError, ValueError) as error:
            return f"Could not retrieve arXiv paper: {error}"
        authors = ", ".join(paper.authors)
        return (
            f"Title: {paper.title}\n"
            f"arXiv ID: {paper.arxiv_id} | Published: {paper.published} | "
            f"Updated: {paper.updated}\n"
            f"Categories: {', '.join(paper.categories)}\n"
            f"Authors: {authors}\n"
            f"Abstract: {paper.abstract}\n"
            f"PDF: {paper.pdf_url}"
        )

    def index_paper(arxiv_id: str) -> str:
        """Download a paper's PDF, extract its text, and index it in the local library.

        Call this for a few of the most relevant papers from search results so
        their full text (methods, results) becomes available to search_library.
        Takes longer than a search; only index papers you actually need deep
        detail from.
        """
        try:
            paper = tools.arxiv.get_paper(arxiv_id)
        except (LookupError, ValueError) as error:
            return f"Could not retrieve arXiv paper: {error}"
        if tools.library.has_paper(paper.arxiv_id):
            return f"Paper arXiv:{paper.arxiv_id} is already indexed in the local library."
        try:
            pdf_path = tools.arxiv.download_pdf(paper.arxiv_id, tools.pdf_dir)
            text = extract_text(pdf_path)
        except Exception as error:
            return (
                f"Downloaded PDF text extraction failed for arXiv:{paper.arxiv_id}: {error}. "
                "You can still answer from its abstract."
            )
        chunk_count = tools.library.add_paper(paper, text)
        if chunk_count == 0:
            return (
                f"Warning: no readable text could be extracted from the PDF of "
                f"arXiv:{paper.arxiv_id}. Use its abstract instead."
            )
        return (
            f"Indexed arXiv:{paper.arxiv_id} ({paper.title}) with {chunk_count} text chunks. "
            "Full-text passages are now available via search_library."
        )

    def search_library(query: str, max_results: int = 8, max_per_paper: int = 3) -> str:
        """Search the locally indexed full text of papers (hybrid semantic + keyword).

        Use this when you need details beyond abstracts: methods, results,
        limitations, or comparisons. Only finds papers already added with
        index_paper. Returns matched passages with their source paper and
        section.

        ``max_per_paper`` limits how many chunks from any single paper may
        appear in the top results (default 3), so one verbose paper cannot
        crowd every other source out of the context. Set to 0 to disable.
        """
        chunks = tools.library.search(query, k=max_results, max_per_paper=max_per_paper)
        return format_chunks(chunks)

    def lookup_citations(arxiv_id: str) -> str:
        """List influential papers that cite a given arXiv paper, via OpenAlex.

        Use for citation tracking / follow-up questions (for example, "what
        improved on the original transformer paper?"). Returns citing paper
        titles, authors, years, and arXiv IDs when available, ranked by
        citation count. The IDs can be passed straight to ``get_paper`` or
        ``index_paper`` for a closer read. Accepts IDs like "1706.03762".
        """
        try:
            arxiv_id = normalize_arxiv_id(arxiv_id)
        except ValueError as error:
            return f"Could not parse arXiv ID: {error}"

        work, error = openalex_get(
            OPENALEX_WORK_URL.format(arxiv_id=arxiv_id), {"select": "id"}
        )
        if error:
            return error
        if work.status_code == 404:
            return f"OpenAlex has no record for arXiv:{arxiv_id}; citation lookup unavailable."
        if work.status_code != 200:
            return f"OpenAlex request failed with HTTP {work.status_code}."
        openalex_id = work.json().get("id", "").rsplit("/", 1)[-1]
        if not openalex_id:
            return f"OpenAlex returned no identifier for arXiv:{arxiv_id}."

        citing, error = openalex_get(
            OPENALEX_WORKS_URL,
            {
                "filter": f"cites:{openalex_id}",
                "per-page": 15,
                "select": "id,title,publication_year,authorships,ids",
                "sort": "cited_by_count:desc",
            },
        )
        if error:
            return error
        if citing.status_code != 200:
            return f"OpenAlex citation request failed with HTTP {citing.status_code}."
        items = citing.json().get("results", [])
        if not items:
            return f"OpenAlex lists no citing papers for arXiv:{arxiv_id}."

        unique = dedupe_with_ids(items)  # prefer duplicates that carry an arXiv ID

        lines = [f"Papers citing arXiv:{arxiv_id} (most cited first):"]
        for index, item in enumerate(unique, 1):
            title = item.get("title") or "Unknown title"
            authors = ", ".join(
                author.get("author", {}).get("display_name", "")
                for author in item.get("authorships", [])[:6]
            )
            year = item.get("publication_year") or "n.d."
            line = f"{index}. {title} — {authors or 'Unknown authors'} ({year})"
            found_id = arxiv_id_of(item)
            if found_id:
                line += f" — arXiv:{found_id}"
            lines.append(line)
        return "\n".join(lines)

    def find_influential_papers(topic: str, max_results: int = 10) -> str:
        """Find the most-cited papers on a topic via OpenAlex.

        Use this FIRST for "most important / influential / foundational /
        landmark papers" questions and broad historical overviews. arXiv keyword
        relevance cannot rank papers by importance, but citation counts can.
        Papers must match the topic in title or abstract, so off-topic
        mega-cited works (frameworks, benchmarks) cannot crowd the list; for
        niche topics with no title/abstract match the tool falls back to loose
        relevance-ranked matches and labels them. Returns titles, authors,
        years, citation counts, and arXiv IDs when available, sorted by
        citation count. Accepts a topic like "deep learning" or "transformer
        attention".
        """
        max_results = max(1, min(int(max_results), 25))
        base = {
            "per-page": max_results,
            "select": "title,publication_year,authorships,cited_by_count,ids",
        }
        attempts = (
            # Relevance floor: rank citation-matched works on title/abstract.
            # Plain search + citation sort lets papers that merely mention the
            # topic (GPT-4, PyTorch, ImageNet) outrank every real paper on it.
            {
                **base,
                "filter": f"title_and_abstract.search:{topic}",
                "sort": "cited_by_count:desc",
            },
            # Niche-topic fallback: loose match, relevance order, labeled below.
            {**base, "search": topic},
        )
        items: list[dict] = []
        fell_back = False
        failure = ""
        for params in attempts:
            response, error = openalex_get(OPENALEX_WORKS_URL, params)
            if error:
                failure = error
                continue
            if response.status_code != 200:
                failure = f"OpenAlex search failed with HTTP {response.status_code}."
                continue
            items = dedupe_with_ids(response.json().get("results", []))
            if items:
                fell_back = "search" in params
                break
        if not items:
            return failure or f"OpenAlex found no highly cited works for: {topic}"
        lines = [f"Most-cited papers for: {topic}"]
        if fell_back:
            lines.append(
                "Note: no paper matched the topic in title or abstract; these are "
                "the loosest relevance matches — verify each is actually on-topic."
            )
        for index, item in enumerate(items, 1):
            title = item.get("title") or "Unknown title"
            authors = ", ".join(
                author.get("author", {}).get("display_name", "")
                for author in item.get("authorships", [])[:6]
            )
            year = item.get("publication_year") or "n.d."
            cites = item.get("cited_by_count") or 0
            line = (
                f"{index}. {title} — {authors or 'Unknown authors'} ({year}) — "
                f"{cites:,} citations"
            )
            found_id = arxiv_id_of(item)
            if found_id:
                line += f" — arXiv:{found_id}"
            lines.append(line)
        return "\n".join(lines)

    return [
        _budget_guarded(search_arxiv, "search_arxiv"),
        _budget_guarded(get_paper, "get_paper"),
        _budget_guarded(index_paper, "index_paper"),
        _budget_guarded(search_library, "search_library"),
        _budget_guarded(lookup_citations, "lookup_citations"),
        _budget_guarded(find_influential_papers, "find_influential_papers"),
    ]
