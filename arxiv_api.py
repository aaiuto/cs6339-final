"""Client for the public arXiv Atom API.

Provides search, single-paper lookup, and PDF downloads with the request
spacing arXiv asks for, exponential-backoff retries, and an on-disk response
cache so repeated test runs do not hammer the API.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree

import requests
from tenacity import retry, stop_after_attempt, wait_exponential

API_URL = "https://export.arxiv.org/api/query"
PDF_URL_TEMPLATE = "https://arxiv.org/pdf/{arxiv_id}"
DEFAULT_CACHE_DIR = Path(__file__).with_name("data") / "arxiv_cache"
DEFAULT_DATA_DIR = Path(__file__).with_name("data")

ATOM_NS = {
    "atom": "http://www.w3.org/2005/Atom",
    "arxiv": "http://arxiv.org/schemas/atom",
}

_ID_NOISE = re.compile(r"^(?:arXiv:|abs/|pdf/)?(.*?)(?:\.pdf)?(?:v\d+)?$")
_SAFE_TERM_RE = re.compile(r"^[\w.-]+$")
# Question scaffolding and "importance" wording carry no arXiv metadata signal;
# stripping them stops natural-language questions from producing zero matches.
_SEARCH_STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "for", "in", "on", "to", "with", "by",
    "from", "as", "at", "is", "are", "was", "were", "be", "been", "being",
    "do", "does", "did", "that", "this", "these", "those", "it", "its",
    "what", "which", "who", "whom", "how", "why", "when", "where",
    "paper", "papers", "published", "publication", "last", "past", "over",
    "across", "years", "year", "most", "important", "influential",
    "landmark", "foundational", "key", "main", "recent", "latest",
}


def normalize_arxiv_id(raw_id: str) -> str:
    """Reduce an arXiv identifier to its canonical form, e.g. ``2305.00501``.

    Accepts prefixed forms such as ``arXiv:2305.00501v3``,
    ``abs/2305.00501``, and PDF URLs, stripping the ``vN`` version suffix so
    the same paper is recognized regardless of which URL form was seen.
    """
    cleaned = raw_id.strip()
    if cleaned.startswith("http"):
        cleaned = cleaned.rstrip("/")
        if "/pdf/" in cleaned:
            cleaned = cleaned.split("/pdf/", 1)[1]
        elif "/abs/" in cleaned:
            cleaned = cleaned.split("/abs/", 1)[1]
    match = _ID_NOISE.match(cleaned)
    normalized = (match.group(1) if match else cleaned).strip()
    if not normalized:
        raise ValueError(f"Cannot parse arXiv ID from {raw_id!r}")
    return normalized


@dataclass(frozen=True)
class SearchStats:
    """Diagnostics from the most recent :meth:`ArxivClient.search` call."""

    raw_count: int = 0
    kept_count: int = 0
    since: str | None = None
    used_fallback: bool = False


@dataclass(frozen=True)
class ArxivPaper:
    """Normalized metadata for one arXiv paper."""

    arxiv_id: str
    title: str
    abstract: str
    authors: tuple[str, ...]
    published: str
    updated: str
    categories: tuple[str, ...]
    pdf_url: str

    @property
    def year(self) -> int:
        return int(self.published[:4]) if self.published[:4].isdigit() else 0

    def citation(self) -> str:
        """Short citation string for inclusion in agent responses."""
        if len(self.authors) > 1:
            authors = f"{self.authors[0]} et al."
        else:
            authors = self.authors[0] if self.authors else "Unknown author"
        return f"{authors} ({self.year}). {self.title}. arXiv:{self.arxiv_id}"


def _parse_entry(entry: ElementTree.Element) -> ArxivPaper | None:
    """Convert one Atom entry into an :class:`ArxivPaper`, skipping malformed entries."""
    id_url = entry.findtext("atom:id", default="", namespaces=ATOM_NS)
    arxiv_id = normalize_arxiv_id(id_url.split("/abs/")[-1]) if "/abs/" in id_url else None
    if arxiv_id is None:
        return None

    def text_of(tag: str) -> str:
        node = entry.find(tag, ATOM_NS)
        return re.sub(r"\s+", " ", node.text).strip() if node is not None and node.text else ""

    authors = tuple(
        author.findtext("atom:name", default="", namespaces=ATOM_NS).strip()
        for author in entry.findall("atom:author", ATOM_NS)
    )
    categories = tuple(
        cat.get("term", "") for cat in entry.findall("atom:category", ATOM_NS) if cat.get("term")
    )
    pdf_url = ""
    pdf_entry = entry.find("arxiv:pdf", ATOM_NS)
    if pdf_entry is not None and pdf_entry.text:
        pdf_url = pdf_entry.text.strip()
    return ArxivPaper(
        arxiv_id=arxiv_id,
        title=text_of("atom:title"),
        abstract=text_of("atom:summary"),
        authors=authors,
        published=text_of("atom:published"),
        updated=text_of("atom:updated"),
        categories=categories,
        pdf_url=pdf_url or PDF_URL_TEMPLATE.format(arxiv_id=arxiv_id),
    )


class ArxivClient:
    """arXiv API wrapper with throttling, retries, and disk caching."""

    def __init__(
        self,
        cache_dir: str | Path = DEFAULT_CACHE_DIR,
        min_interval: float = 3.0,
        timeout: float = 30.0,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._min_interval = min_interval
        self._timeout = timeout
        self._lock = threading.Lock()
        self._last_request_at = 0.0
        self.last_search_stats = SearchStats()
        self._session = requests.Session()
        self._session.headers["User-Agent"] = "cs6339-research-assistant/1.0 (course project)"

    # -- low-level HTTP ---------------------------------------------------

    def _throttled_get(self, params: dict) -> str:
        """GET the API, spacing requests by ``min_interval`` seconds."""
        with self._lock:
            wait_for = self._last_request_at + self._min_interval - time.monotonic()
            if wait_for > 0:
                time.sleep(wait_for)
            self._last_request_at = time.monotonic()
        return self._get_with_retries(params)

    @retry(
        reraise=True,
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=2, min=2, max=30),
    )
    def _get_with_retries(self, params: dict) -> str:
        response = self._session.get(API_URL, params=params, timeout=self._timeout)
        if response.status_code >= 500:
            raise requests.HTTPError(f"arXiv server error {response.status_code}")
        response.raise_for_status()
        return response.text

    # -- caching ----------------------------------------------------------

    def _cache_path_for(self, params: dict) -> Path:
        key = hashlib.sha1(json.dumps(params, sort_keys=True).encode()).hexdigest()
        return self.cache_dir / f"search_{key}.json"

    def _cached_or_fetch(self, params: dict) -> list[dict]:
        cache_file = self._cache_path_for(params)
        if cache_file.exists():
            return json.loads(cache_file.read_text())
        entries = self._entries_from_xml(self._throttled_get(params))
        cache_file.write_text(json.dumps(entries, indent=2))
        return entries

    @staticmethod
    def _entries_from_xml(xml: str) -> list[dict]:
        root = ElementTree.fromstring(xml)
        entries = []
        for entry in root.findall("atom:entry", ATOM_NS):
            paper = _parse_entry(entry)
            if paper is not None:
                entries.append(
                    {
                        "arxiv_id": paper.arxiv_id,
                        "title": paper.title,
                        "abstract": paper.abstract,
                        "authors": list(paper.authors),
                        "published": paper.published,
                        "updated": paper.updated,
                        "categories": list(paper.categories),
                        "pdf_url": paper.pdf_url,
                    }
                )
        return entries

    @staticmethod
    def _paper_from_dict(entry: dict) -> ArxivPaper:
        return ArxivPaper(
            arxiv_id=entry["arxiv_id"],
            title=entry["title"],
            abstract=entry["abstract"],
            authors=tuple(entry["authors"]),
            published=entry["published"],
            updated=entry["updated"],
            categories=tuple(entry["categories"]),
            pdf_url=entry["pdf_url"],
        )

    # -- public API -------------------------------------------------------

    def _build_search_query(
        self,
        query: str,
        categories: list[str] | None = None,
    ) -> str:
        """Compose an arXiv ``search_query`` expression from user parts.

        Each word is a separate ``all:`` term joined with ``AND``. Quoting the
        whole query as one phrase made natural-language questions (e.g.
        "XGBoost weighted quantile sketch") return nothing, because arXiv
        required those words to appear verbatim in the metadata.

        Recency (``since``) is deliberately not part of the server query: the
        API's ``submittedDate`` range syntax is unreliable (it intermittently
        returns HTTP 500, and rejects open-ended upper bounds), so recency is
        applied client-side in :meth:`search` instead.
        """
        terms = [part.strip("\"'") for part in query.split() if part.strip()]
        terms = [re.sub(r"^[^\w.-]+|[^\w.-]+$", "", term) for term in terms]
        terms = [term for term in terms if term and term.casefold() not in _SEARCH_STOPWORDS]
        if not terms:
            raise ValueError("Query is empty")
        parts = [
            f"all:{term}" if _SAFE_TERM_RE.fullmatch(term) else f'all:"{term}"'
            for term in terms
        ]
        if categories:
            # Parentheses matter: without them, ``A AND B OR C`` matches any C.
            parts.append("(" + " OR ".join(f"cat:{cat}" for cat in categories) + ")")
        return " AND ".join(parts)

    def search(
        self,
        query: str,
        max_results: int = 10,
        categories: list[str] | None = None,
        since: str | None = None,
        fallback_to_older: bool = False,
    ) -> list[ArxivPaper]:
        """Search arXiv and return up to ``max_results`` matching papers.

        ``since`` is applied client-side after fetching: the API's
        ``submittedDate`` ranges proved unreliable (intermittent HTTP 500
        and rejection of open-ended ``*`` bounds), so no ranged query is sent.
        Extra results are fetched when ``since`` is set to avoid short lists.

        With ``fallback_to_older=True``, older matches are returned when the
        recency filter removes everything. The same fetched entries are reused,
        so this costs no extra HTTP request. Diagnostics are stored on
        ``last_search_stats`` for the caller to explain the result.
        """
        max_results = max(1, min(int(max_results), 50))
        fetch_size = max(max_results * 5, 20) if since else max_results
        params = {
            "search_query": self._build_search_query(query, categories),
            "start": 0,
            "max_results": min(fetch_size, 100),
            "sortBy": "relevance",
        }
        entries = self._cached_or_fetch(params)
        raw_count = len(entries)
        kept = (
            [entry for entry in entries if entry["published"][:10] >= since]
            if since
            else list(entries)
        )
        used_fallback = False
        if not kept and since and fallback_to_older and entries:
            kept = list(entries)
            used_fallback = True
        results = kept[:max_results]
        self.last_search_stats = SearchStats(
            raw_count=raw_count,
            kept_count=len(results),
            since=since,
            used_fallback=used_fallback,
        )
        return [self._paper_from_dict(entry) for entry in results]

    def get_paper(self, arxiv_id: str) -> ArxivPaper:
        """Fetch metadata for one paper by ID (raising if it does not exist)."""
        arxiv_id = normalize_arxiv_id(arxiv_id)
        params = {"id_list": arxiv_id, "max_results": 1}
        entries = self._cached_or_fetch(params)
        if not entries:
            raise LookupError(f"No arXiv paper found for ID {arxiv_id}")
        return self._paper_from_dict(entries[0])

    def download_pdf(self, arxiv_id: str, data_dir: str | Path = DEFAULT_DATA_DIR) -> Path:
        """Download a paper PDF, reusing a previously downloaded copy."""
        arxiv_id = normalize_arxiv_id(arxiv_id)
        data_dir = Path(data_dir)
        data_dir.mkdir(parents=True, exist_ok=True)
        dest = data_dir / f"{arxiv_id}.pdf"
        if dest.exists() and dest.stat().st_size > 0:
            return dest
        response = self._session.get(
            PDF_URL_TEMPLATE.format(arxiv_id=arxiv_id),
            timeout=120,
            stream=True,
        )
        response.raise_for_status()
        tmp = dest.with_suffix(".part")
        with tmp.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=64 * 1024):
                handle.write(chunk)
        tmp.rename(dest)
        return dest


def main() -> None:
    """Small command-line smoke test for the arXiv client."""
    client = ArxivClient()
    for paper in client.search("retrieval augmented generation", max_results=5, since="2021-01-01"):
        print(f"- {paper.arxiv_id} ({paper.year}): {paper.title}")


if __name__ == "__main__":
    main()
