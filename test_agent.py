"""Tests for the Academic Research Assistant modules.

Offline tests (fast, no network/credentials) cover ID parsing, PDF chunking,
the hybrid vector store, and tool formatting. Live tests are marked ``live``
and require network access plus a GOOGLE_API_KEY for the end-to-end agent
test; run them explicitly:

    pytest test_agent.py -m "not live"     # offline only
    pytest test_agent.py                   # everything
    pytest test_agent.py -m live           # live only
"""

from __future__ import annotations

import re
from datetime import date

import pytest

from agent import (
    AGENT_RECURSION_LIMIT,
    CITATION_MISSING_CAP,
    MAX_DETAIL_PAPERS,
    MIN_METRIC_SCORE,
    MAX_DETAIL_TOOL_CALLS,
    SYSTEM_PROMPT,
    UNGROUNDED_REFERENCE_CAP,
    JudgeScores,
    _parse_judge_json,
    _parse_judge_with_retry,
    answer_query,
    create_research_agent,
    judge_response,
    fix_comma_citations,
    renumber_citations,
    _citation_issue,
    message_text,
    revise_answer,
)
from arxiv_api import ArxivClient, ArxivPaper, SearchStats, normalize_arxiv_id
from pdf_extract import chunk_text, extract_text
from tools import RECENT_YEARS_WINDOW, ResearchTools, build_tools
from vector_store import RetrievedChunk, PaperVectorStore, format_chunks, tokenize


# ---------------------------------------------------------------------------
# arXiv API client (offline parts)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("1706.03762", "1706.03762"),
        ("arXiv:1706.03762", "1706.03762"),
        ("1706.03762v2", "1706.03762"),
        ("abs/1706.03762", "1706.03762"),
        ("https://arxiv.org/abs/1706.03762v1", "1706.03762"),
        ("https://arxiv.org/pdf/cs/0303103.pdf", "cs/0303103"),
    ],
)
def test_normalize_arxiv_id(raw, expected):
    assert normalize_arxiv_id(raw) == expected


def test_normalize_arxiv_id_rejects_garbage():
    with pytest.raises(ValueError):
        normalize_arxiv_id("   ")


def _paper_entry(arxiv_id: str, published: str, title: str = "Test paper") -> dict:
    return {
        "arxiv_id": arxiv_id,
        "title": title,
        "abstract": "An abstract.",
        "authors": ["A. Author"],
        "published": published,
        "updated": published,
        "categories": ["cs.LG"],
        "pdf_url": f"https://arxiv.org/pdf/{arxiv_id}",
    }


def test_build_search_query_ands_individual_terms():
    client = ArxivClient(min_interval=0.0)
    assert client._build_search_query("XGBoost weighted quantile sketch") == (
        "all:XGBoost AND all:weighted AND all:quantile AND all:sketch"
    )
    assert 'all:"' not in client._build_search_query("graph neural networks")
    assert client._build_search_query(
        "what are the most important papers on graph neural networks"
    ) == "all:graph AND all:neural AND all:networks"
    assert client._build_search_query("x", ["cs.AI", "cs.LG"]) == (
        "all:x AND (cat:cs.AI OR cat:cs.LG)"
    )
    with pytest.raises(ValueError):
        client._build_search_query("?!")


def test_search_reports_raw_count_and_falls_back_to_older(monkeypatch, tmp_path):
    client = ArxivClient(cache_dir=tmp_path, min_interval=0.0)
    entries = [_paper_entry("1602.04938", "2016-02-15T00:00:00Z", "XGBoost")]
    monkeypatch.setattr(client, "_cached_or_fetch", lambda params: entries)

    papers = client.search("XGBoost", max_results=3, since="2021-01-01", fallback_to_older=True)

    assert papers and papers[0].arxiv_id == "1602.04938"
    assert client.last_search_stats.raw_count == 1
    assert client.last_search_stats.used_fallback

    client.search("XGBoost", max_results=3, since="2021-01-01")
    assert client.last_search_stats.raw_count == 1
    assert not client.last_search_stats.used_fallback


def test_search_without_raw_matches_has_empty_stats(monkeypatch, tmp_path):
    client = ArxivClient(cache_dir=tmp_path, min_interval=0.0)
    monkeypatch.setattr(client, "_cached_or_fetch", lambda params: [])

    assert client.search("nonexistent phrase", since="2021-01-01", fallback_to_older=True) == []
    assert client.last_search_stats.raw_count == 0
    assert not client.last_search_stats.used_fallback


def test_arxiv_paper_citation_and_year():
    paper = ArxivPaper(
        arxiv_id="1706.03762",
        title="Attention Is All You Need",
        abstract="We propose the Transformer.",
        authors=("Ashish Vaswani", "Noam Shazeer", "Niki Parmar"),
        published="2017-06-12T17:47:14Z",
        updated="2017-06-12T17:47:14Z",
        categories=("cs.CL", "cs.LG"),
        pdf_url="https://arxiv.org/pdf/1706.03762",
    )
    assert paper.year == 2017
    assert "et al." in paper.citation()
    assert "Attention Is All You Need" in paper.citation()


@pytest.mark.live
def test_arxiv_search_live():
    papers = ArxivClient(min_interval=0.0).search(
        "retrieval augmented generation", max_results=3, since="2021-01-01"
    )
    assert papers, "live arXiv search should return results"
    for paper in papers:
        assert paper.title
        assert paper.abstract
        assert int(paper.published[:4]) >= 2021


@pytest.mark.live
def test_arxiv_get_paper_and_pdf_live():
    client = ArxivClient(min_interval=0.0)
    paper = client.get_paper("1706.03762")
    assert paper.arxiv_id == "1706.03762"
    assert "Attention Is All You Need" in paper.title
    assert paper.pdf_url.startswith("https://arxiv.org/pdf/")


# ---------------------------------------------------------------------------
# PDF extraction and chunking
# ---------------------------------------------------------------------------


def test_chunk_text_uses_headings_and_windows(tmp_path):
    long_method = ("Detailed method description sentence. " * 60).strip()
    text = (
        "Abstract\n"
        "This is the abstract of a test paper.\n"
        "3 Method\n"
        f"{long_method}\n"
        "4 Experiments\n"
        "We evaluated on three benchmarks and won.\n"
    )
    chunks = chunk_text(text, max_chars=400, overlap=50)
    sections = [chunk.section for chunk in chunks]
    assert "Abstract" in sections
    assert "3 Method" in sections
    # The long method body must be split into multiple chunks.
    method_chunks = [c for c in chunks if c.section == "3 Method"]
    assert len(method_chunks) >= 2
    # All original content is represented somewhere.
    assert "evaluated on three benchmarks" in " ".join(c.text for c in chunks)


def test_chunk_text_empty_input():
    assert chunk_text("   \n  ") == []


def test_extract_text_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        extract_text(tmp_path / "nope.pdf")


@pytest.mark.live
def test_extract_text_on_downloaded_pdf():
    client = ArxivClient(min_interval=0.0)
    path = client.download_pdf("1706.03762")
    text = extract_text(path)
    assert "transformer" in text.casefold()
    chunks = chunk_text(text)
    assert len(chunks) >= 5


# ---------------------------------------------------------------------------
# Vector store
# ---------------------------------------------------------------------------


def _synthetic_paper(index: int, topic: str) -> ArxivPaper:
    return ArxivPaper(
        arxiv_id=f"9999.{index:04d}",
        title=f"A paper about {topic}",
        # Keep the abstract short and free of search-query stopwords like "for"
        # so BM25 matches come only from the body text added in each test.
        abstract=f"This paper studies {topic}.",
        authors=("Ada Lovelace", "Alan Turing"),
        published=f"202{index}-01-01T00:00:00Z",
        updated=f"202{index}-01-01T00:00:00Z",
        categories=("cs.LG",),
        pdf_url=f"https://arxiv.org/pdf/9999.{index:04d}",
    )


def test_tokenize_is_case_and_punctuation_insensitive():
    assert tokenize("Attention-Is ALL you NEED 2.0!") == [
        "attention",
        "is",
        "all",
        "you",
        "need",
        "2",
        "0",
    ]


def test_vector_store_add_and_hybrid_search(tmp_path):
    store = PaperVectorStore(persist_dir=tmp_path / "chroma")
    rl = _synthetic_paper(1, "reinforcement learning for robot locomotion")
    nlp = _synthetic_paper(2, "transformer attention and machine translation")
    filler = _synthetic_paper(3, "protein folding simulation")
    # Three documents: with only two, BM25 idf degenerates to zero for any
    # term appearing in a single document, which would make keyword fusion a no-op.
    store.add_paper(rl, rl.abstract + " " + "robot policy gradient locomotion control " * 30)
    store.add_paper(nlp, nlp.abstract + " " + "self attention encoder decoder translation " * 30)
    store.add_paper(filler, filler.abstract + " " + "molecular dynamics folding energy landscape " * 30)
    assert store.chunk_count == 3
    assert store.has_paper("9999.0001")

    results = store.search("policy gradients for robot control", k=2)
    assert results, "search should return something"
    assert results[0].arxiv_id == "9999.0001", (
        f"RL paper should rank first, got {results[0].arxiv_id}"
    )

    results = store.search("self-attention encoder decoder translation", k=2)
    assert results[0].arxiv_id == "9999.0002"

    # Persisted store reloads from disk.
    reloaded = PaperVectorStore(persist_dir=tmp_path / "chroma")
    assert reloaded.chunk_count == 3


def test_per_paper_cap_prefers_diversity_then_backfills():
    def chunk(paper: str, position: int) -> RetrievedChunk:
        return RetrievedChunk(
            text=f"chunk {position} of {paper}",
            section="body",
            arxiv_id=paper,
            title=f"Paper {paper}",
            authors=(),
            published="",
            pdf_url="",
            score=float(position),
        )

    # Paper A dominates the ranking; paper B gets the next free slot.
    ranked = [chunk("A", i) for i in range(6)] + [chunk("B", 0)]
    selected = PaperVectorStore._cap_per_paper(ranked, k=4, max_per_paper=3)
    assert [c.arxiv_id for c in selected] == ["A", "A", "A", "B"]

    # Single-paper ranking: backfill restores a full k instead of starving.
    ranked = [chunk("A", i) for i in range(5)]
    selected = PaperVectorStore._cap_per_paper(ranked, k=4, max_per_paper=3)
    assert [c.arxiv_id for c in selected] == ["A"] * 4

    # max_per_paper <= 0 disables the cap entirely.
    selected = PaperVectorStore._cap_per_paper(ranked, k=4, max_per_paper=0)
    assert [c.arxiv_id for c in selected] == ["A"] * 4


def test_search_fills_k_when_one_paper_dominates(tmp_path):
    store = PaperVectorStore(persist_dir=tmp_path / "chroma")
    paper = _synthetic_paper(1, "policy gradient control for robot locomotion")
    # A long, repetitive body produces many chunks, all about the query topic.
    store.add_paper(paper, paper.abstract + " " + "policy gradient robot control locomotion " * 300)
    assert store.chunk_count >= 6, "test needs more chunks than k to exercise the cap"
    results = store.search("policy gradient robot control", k=5)
    assert len(results) == 5, "backfill must keep returning k results for a single paper"
    assert all(r.arxiv_id == paper.arxiv_id for r in results)


def test_vector_store_empty_search():
    store = PaperVectorStore(persist_dir="/tmp/cs6339-empty-chroma")
    assert store.search("anything") == []


def test_bm25_index_is_cached(tmp_path):
    store = PaperVectorStore(persist_dir=tmp_path / "chroma")
    paper = _synthetic_paper(1, "reinforcement learning")
    store.add_paper(paper, paper.abstract + " " + "robot policy gradient " * 30)
    # First search builds the BM25 index.
    store.search("robot policy gradient", k=1)
    assert store._bm25_index is not None, "BM25 index should be cached after first search"
    # Second search reuses the cached index.
    store.search("robot policy gradient", k=1)
    assert store._bm25_index is not None
    # Adding a new paper invalidates the cache.
    paper2 = _synthetic_paper(2, "transformer attention")
    store.add_paper(paper2, paper2.abstract + " " + "self attention encoder " * 30)
    assert store._bm25_index is None, "BM25 index should be invalidated after add_paper"
    # Next search rebuilds it.
    store.search("self attention encoder", k=1)
    assert store._bm25_index is not None


def test_format_chunks_empty_and_populated(tmp_path):
    assert "No matching" in format_chunks([])
    store = PaperVectorStore(persist_dir=tmp_path / "chroma")
    paper = _synthetic_paper(3, "contrastive learning")
    store.add_paper(paper, paper.abstract)
    results = store.search("contrastive learning", k=1)
    assert "[Source:" in format_chunks(results)


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


def _offline_tools(tmp_path) -> ResearchTools:
    store = PaperVectorStore(persist_dir=tmp_path / "chroma")
    paper = _synthetic_paper(4, "graph neural networks for molecular property prediction")
    store.add_paper(paper, paper.abstract + " " + "message passing neural networks " * 20)
    return ResearchTools(arxiv=ArxivClient(min_interval=0.0), library=store)


def test_create_research_agent_exposes_library_on_tools(monkeypatch, tmp_path):
    captured = {}

    def fake_create_agent(**kwargs):
        captured.update(kwargs)
        return "agent"

    monkeypatch.setattr("agent.create_agent", fake_create_agent)
    library = PaperVectorStore(persist_dir=tmp_path / "chroma")

    agent, tools = create_research_agent(
        arxiv=ArxivClient(min_interval=0.0), library=library
    )

    assert agent == "agent"
    assert tools.library is library  # the frontend's sidebar reads this object
    assert len(captured["tools"]) == 6


def test_build_tools_returns_six_callable_tools(tmp_path):
    tools = build_tools(_offline_tools(tmp_path))
    assert [t.__name__ for t in tools] == [
        "search_arxiv",
        "get_paper",
        "index_paper",
        "search_library",
        "lookup_citations",
        "find_influential_papers",
    ]
    for tool in tools:
        assert tool.__doc__, f"{tool.__name__} needs a docstring for the LLM"


def test_search_library_tool_offline(tmp_path):
    tools = build_tools(_offline_tools(tmp_path))
    search_library = tools[3]
    output = search_library("message passing networks for molecules")
    assert "graph neural networks" in output.lower()
    assert "9999.0004" in output


def test_search_library_tool_max_per_paper(tmp_path):
    tools = build_tools(_offline_tools(tmp_path))
    search_library = tools[3]
    # With max_per_paper=1, only one chunk per paper appears.
    output = search_library("message passing networks for molecules", max_results=5, max_per_paper=1)
    # Count how many distinct papers appear in the output.
    arxiv_ids = re.findall(r"arXiv:(\d+\.\d+)", output)
    distinct = len(set(arxiv_ids))
    assert distinct <= 5, f"Expected at most 5 distinct papers, got {distinct}"
    # With max_per_paper=0 (disabled), all chunks from a single paper could appear.
    output_full = search_library("message passing networks for molecules", max_results=5, max_per_paper=0)
    assert "graph neural networks" in output_full.lower()


def test_search_arxiv_tool_enforces_recency_offline(tmp_path):
    calls = []

    class FakeArxiv:
        def search(self, query, max_results=10, since=None, fallback_to_older=False):
            calls.append((query, max_results, since, fallback_to_older))
            return [_synthetic_paper(1, "recent work")]

    store = PaperVectorStore(persist_dir=tmp_path / "chroma")
    tools = build_tools(ResearchTools(arxiv=FakeArxiv(), library=store))

    tools[0]("graph neural networks", max_results=4)
    assert calls[0][1] == 4
    assert calls[0][2] is not None
    assert calls[0][3]  # fallback is requested for recency-filtered searches
    assert int(calls[0][2][:4]) == date.today().year - RECENT_YEARS_WINDOW

    tools[0]("graph neural networks", include_older=True)
    assert calls[1][2] is None
    assert not calls[1][3]


def test_search_arxiv_tool_expands_scope_for_historical_questions(tmp_path):
    calls = []

    class FakeArxiv:
        def search(self, query, max_results=10, since=None, fallback_to_older=False):
            calls.append(since)
            return [_synthetic_paper(1, "landmark work")]

    store = PaperVectorStore(persist_dir=tmp_path / "chroma")
    search_arxiv = build_tools(ResearchTools(arxiv=FakeArxiv(), library=store))[0]

    search_arxiv("most important papers published in the last 25 years")
    assert calls[-1] is None  # long window overrides the five-year preference

    search_arxiv("who are the most influential authors in graph neural networks")
    assert calls[-1] is None  # influence questions need the historical record

    search_arxiv("recent graph neural networks for molecules")
    assert calls[-1] is not None  # ordinary topic stays recent

    search_arxiv("the most important recent papers on contrastive learning")
    assert calls[-1] is not None  # "recent" wins over the influence wording


def test_search_arxiv_tool_relaxes_overlong_query(tmp_path):
    calls = []

    class FakeArxiv:
        def __init__(self):
            self.last_search_stats = SearchStats()

        def search(self, query, max_results=10, since=None, fallback_to_older=False):
            calls.append(query)
            if len(query.split()) > 5:
                self.last_search_stats = SearchStats(raw_count=0, since=since)
                return []
            self.last_search_stats = SearchStats(raw_count=5, kept_count=1, since=since)
            return [_synthetic_paper(1, "graph neural networks")]

    store = PaperVectorStore(persist_dir=tmp_path / "chroma")
    search_arxiv = build_tools(ResearchTools(arxiv=FakeArxiv(), library=store))[0]

    output = search_arxiv("what are graph neural networks for molecules")

    assert len(calls) == 3  # original plus two relaxations, not six retries
    assert calls[-1] == "what are graph neural networks"
    assert "searched as:" in output


def test_search_arxiv_tool_explains_recency_filtered_results(tmp_path):
    class FakeArxiv:
        def __init__(self):
            self.last_search_stats = SearchStats()

        def search(self, query, max_results=10, since=None, fallback_to_older=False):
            self.last_search_stats = SearchStats(
                raw_count=1, kept_count=0, since=since, used_fallback=False
            )
            return []

    store = PaperVectorStore(persist_dir=tmp_path / "chroma")
    search_arxiv = build_tools(ResearchTools(arxiv=FakeArxiv(), library=store))[0]

    output = search_arxiv("XGBoost")

    assert "published before" in output
    assert "include_older=True" in output


def test_search_arxiv_tool_labels_fallback_results(tmp_path):
    class FakeArxiv:
        def __init__(self):
            self.last_search_stats = SearchStats()

        def search(self, query, max_results=10, since=None, fallback_to_older=False):
            self.last_search_stats = SearchStats(
                raw_count=1, kept_count=1, since=since, used_fallback=True
            )
            return [_synthetic_paper(1, "XGBoost")]

    store = PaperVectorStore(persist_dir=tmp_path / "chroma")
    search_arxiv = build_tools(ResearchTools(arxiv=FakeArxiv(), library=store))[0]

    output = search_arxiv("XGBoost")

    assert "showing older papers instead" in output


def test_lookup_citations_uses_openalex_offline(monkeypatch):
    requests_made = []

    class FakeResponse:
        def __init__(self, payload, status_code=200):
            self._payload = payload
            self.status_code = status_code

        def json(self):
            return self._payload

    class FakeSession:
        def __init__(self):
            self.headers = {}

        def get(self, url, params=None, timeout=None):
            requests_made.append((url, params))
            if url.endswith("ARXIV:1706.03762"):
                return FakeResponse({"id": "https://openalex.org/W1"})
            return FakeResponse(
                {
                    "results": [
                        {
                            "title": "Better attention",
                            "publication_year": 2020,
                            "authorships": [{"author": {"display_name": "A. Author"}}],
                            "ids": {"arxiv": "https://arxiv.org/abs/2001.00001v2"},
                        },
                        {
                            "title": "Better attention",
                            "publication_year": 2019,
                            "authorships": [],
                            "ids": {},
                        },
                    ]
                }
            )

    monkeypatch.setenv("OPENALEX_MAILTO", "test@example.edu")
    monkeypatch.setattr("tools.requests.Session", FakeSession)
    lookup = build_tools(ResearchTools(arxiv=None, library=None))[4]

    output = lookup("arXiv:1706.03762v2")

    assert "1. Better attention" in output
    assert "A. Author" in output
    assert "arXiv:2001.00001" in output  # version stripped, usable by index_paper
    assert "(2020)" in output and "(2019)" not in output  # keep duplicate with an ID
    assert output.count("Better attention") == 1  # OpenAlex duplicates collapsed
    assert requests_made[0][0].endswith("ARXIV:1706.03762")
    assert requests_made[0][1]["mailto"] == "test@example.edu"
    assert requests_made[1][1]["filter"] == "cites:W1"
    assert "ids" in requests_made[1][1]["select"]


def test_find_influential_papers_falls_back_to_loose_search(monkeypatch):
    """Niche topic with no title/abstract match retries loosely and labels it."""
    requests_made = []

    class FakeResponse:
        status_code = 200

        def __init__(self, payload):
            self._payload = payload

        def json(self):
            return self._payload

    class FakeSession:
        def __init__(self):
            self.headers = {}

        def get(self, url, params=None, timeout=None):
            requests_made.append((url, params))
            if "filter" in (params or {}):
                return FakeResponse({"results": []})  # strict: no title/abstract match
            return FakeResponse(
                {
                    "results": [
                        {
                            "title": "Some loosely related work",
                            "publication_year": 2021,
                            "cited_by_count": 42,
                            "authorships": [],
                            "ids": {},
                        }
                    ]
                }
            )

    monkeypatch.setattr("tools.requests.Session", FakeSession)
    find = build_tools(ResearchTools(arxiv=None, library=None))[5]

    output = find("niche topic", max_results=5)

    assert len(requests_made) == 2
    assert "filter" in requests_made[0][1]
    assert requests_made[1][1]["search"] == "niche topic"
    assert "verify each is actually on-topic" in output
    assert "Some loosely related work" in output


def test_find_influential_papers_uses_openalex_offline(monkeypatch):
    requests_made = []

    class FakeResponse:
        status_code = 200

        def __init__(self, payload):
            self._payload = payload

        def json(self):
            return self._payload

    class FakeSession:
        def __init__(self):
            self.headers = {}

        def get(self, url, params=None, timeout=None):
            requests_made.append((url, params))
            return FakeResponse(
                {
                    "results": [
                        {
                            "title": "Attention Is All You Need",
                            "publication_year": 2017,
                            "cited_by_count": 153466,
                            "authorships": [
                                {"author": {"display_name": "A. Vaswani"}}
                            ],
                            "ids": {"arxiv": "https://arxiv.org/abs/1706.03762"},
                        },
                        {
                            "title": "Deep Residual Learning for Image Recognition",
                            "publication_year": 2015,
                            "cited_by_count": 293716,
                            "authorships": [],
                            "ids": {},
                        },
                    ]
                }
            )

    monkeypatch.setattr("tools.requests.Session", FakeSession)
    find = build_tools(ResearchTools(arxiv=None, library=None))[5]

    output = find("deep learning", max_results=2)

    assert "Most-cited papers for: deep learning" in output
    assert "153,466 citations" in output
    assert "arXiv:1706.03762" in output
    assert len(requests_made) == 1  # strict attempt succeeded; no fallback needed
    assert requests_made[0][1]["filter"] == "title_and_abstract.search:deep learning"
    assert requests_made[0][1]["sort"] == "cited_by_count:desc"
    assert requests_made[0][1]["per-page"] == 2


def test_system_prompt_permits_multi_paper_detail_budget():
    assert str(MAX_DETAIL_TOOL_CALLS) in SYSTEM_PROMPT
    assert str(MAX_DETAIL_PAPERS) in SYSTEM_PROMPT
    assert "metadata only" in SYSTEM_PROMPT
    assert "older papers and labels them" in SYSTEM_PROMPT
    assert "find_influential_papers(topic) FIRST" in SYSTEM_PROMPT
    assert "include_older=True on the first arXiv search" in SYSTEM_PROMPT


def test_prompts_forbid_uncited_reference_padding():
    from agent import REWRITE_PROMPT

    rule = "never pad the list with retrieved papers you did not cite"
    assert rule in SYSTEM_PROMPT
    assert rule in REWRITE_PROMPT


# ---------------------------------------------------------------------------
# Deterministic citation renumbering (tool-number leakage repair)
# ---------------------------------------------------------------------------

LEAKED_NUMBER_ANSWER = (
    "Contrastive learning trains encoders with a contrastive loss [7]. "
    "Augmentations create positive views of the same image [7].\n\n"
    "References\n\n[7] Ting Chen, Simon Kornblith, Mohammad Norouzi, Geoffrey E. Hinton "
    "(2020). A Simple Framework for Contrastive Learning of Visual Representations. "
    "arXiv:2002.05709\n"
)


def test_renumber_maps_leaked_tool_number_to_one():
    fixed = renumber_citations(LEAKED_NUMBER_ANSWER)
    assert "[7]" not in fixed
    assert fixed.startswith(
        "Contrastive learning trains encoders with a contrastive loss [1]."
    )
    assert "[1] Ting Chen" in fixed
    assert _citation_issue(fixed) == ""


def test_renumber_repairs_unnumbered_single_entry():
    answer = (
        "A claim about SimCLR [7].\n\n"
        "References\n\n"
        "Ting Chen et al. (2020). A Simple Framework for Contrastive Learning of "
        "Visual Representations. arXiv:2002.05709\n"
    )
    fixed = renumber_citations(answer)
    assert "[1] Ting Chen" in fixed
    assert _citation_issue(fixed) == ""


def test_renumber_is_a_noop_when_already_consecutive():
    answer = (
        "Claim one [1]. Claim two [2]. Again [1].\n\n"
        "References\n\n[1] A (2020). One. arXiv:1\n[2] B (2021). Two. arXiv:2\n"
    )
    assert renumber_citations(answer) == answer


def test_renumber_repairs_gapped_list_in_first_citation_order():
    answer = (
        "Uses four [4] first. Then one [1]. Then two [2].\n\n"
        "References\n\n[1] A (2020). One. arXiv:1\n"
        "[2] B (2021). Two. arXiv:2\n"
        "[4] D (2023). Four. arXiv:4\n"
    )
    fixed = renumber_citations(answer)
    assert "Uses four [1] first. Then one [2]. Then two [3]." in fixed
    assert fixed.index("[1] D (2023)") < fixed.index("[2] A (2020)")
    assert _citation_issue(fixed) == ""


def test_renumber_preserves_dot_style_entries():
    answer = (
        "A claim [9].\n\n"
        "References\n\n"
        "9. Ting Chen et al. (2020). A Simple Framework. arXiv:2002.05709\n"
    )
    fixed = renumber_citations(answer)
    assert "1. Ting Chen" in fixed
    assert _citation_issue(fixed) == ""


def test_renumber_bails_on_uncited_padding():
    answer = (
        "Cites one [1] and three [3].\n\n"
        "References\n\n[1] A (2020). One. arXiv:1\n"
        "[2] B (2021). Two. arXiv:2\n"
        "[3] C (2022). Three. arXiv:3\n"
    )
    assert renumber_citations(answer) == answer


def test_renumber_bails_on_multi_orphan_markers():
    answer = (
        "Cites seven [7] and three [3].\n\n"
        "References\n\n[1] A (2020). One. arXiv:1\n"
    )
    assert renumber_citations(answer) == answer


def test_renumber_bails_when_single_entry_but_two_markers():
    answer = (
        "Cites seven [7] and three [3].\n\n"
        "References\n\nTing Chen et al. (2020). One. arXiv:1\n"
    )
    assert renumber_citations(answer) == answer


@pytest.mark.live
def test_arxiv_search_tool_live():
    tools = build_tools(ResearchTools(arxiv=ArxivClient(min_interval=0.0),
                                      library=PaperVectorStore(persist_dir="/tmp/cs6339-tool-chroma")))
    output = tools[0]("contrastive learning vision", max_results=3)
    assert "arXiv" in output and "Abstract" in output


@pytest.mark.live
def test_lookup_citations_tool_live():
    tools = build_tools(ResearchTools(arxiv=ArxivClient(min_interval=0.0),
                                      library=PaperVectorStore(persist_dir="/tmp/cs6339-tool-chroma")))
    output = tools[4]("1706.03762")
    assert "citing" in output.lower()


# ---------------------------------------------------------------------------
# Judge and message helpers (offline where possible)
# ---------------------------------------------------------------------------


def test_parse_judge_json_handles_fences_and_prose():
    raw = 'Sure! Here is the evaluation:\n```json\n{"correctness": 4, "faithfulness": 3, "relevance": 5, "citation_accuracy": 4, "critique": "ok"}\n```'
    data = _parse_judge_json(raw)
    assert data is not None and data["correctness"] == 4


def test_parse_judge_json_rejects_garbage():
    assert _parse_judge_json("I cannot produce JSON.") is None


def test_parse_judge_with_retry_trailing_prose():
    raw = '{"correctness": 4, "faithfulness": 3, "relevance": 5, "citation_accuracy": 4, "critique": "ok"}\n\nThis is extra prose after the JSON.'
    data = _parse_judge_with_retry(raw)
    assert data is not None and data["correctness"] == 4


def test_parse_judge_with_retry_leading_prose():
    raw = 'Here is the JSON:\n{"correctness": 4, "faithfulness": 3, "relevance": 5, "citation_accuracy": 4, "critique": "ok"}'
    data = _parse_judge_with_retry(raw)
    assert data is not None and data["correctness"] == 4


def test_parse_judge_with_retry_balanced_braces():
    # Nested braces should be handled correctly.
    raw = '{"correctness": 4, "critique": "{nested}", "faithfulness": 3, "relevance": 5, "citation_accuracy": 4}'
    data = _parse_judge_with_retry(raw)
    assert data is not None and data["critique"] == "{nested}"


def test_parse_judge_with_retry_fails_gracefully():
    assert _parse_judge_with_retry("totally broken") is None
    assert _parse_judge_with_retry("") is None


def test_message_text_plain_string_content():
    class FakeMessage:
        content = "hello"
        content_blocks = []

    assert message_text(FakeMessage()) == "hello"


class FakeResponse:
    """Minimal stand-in for a LangChain chat response."""

    def __init__(self, content):
        self.content = content


def _patch_fake_chat(monkeypatch, payloads):
    """Replace the judge/rewrite chat model with a scripted fake."""
    calls = {"init": [], "prompts": []}
    responses = iter(payloads)

    class FakeChat:
        def __init__(self, model, temperature=None):
            calls["init"].append((model, temperature))

        def invoke(self, prompt):
            calls["prompts"].append(prompt)
            return FakeResponse(next(responses))

    monkeypatch.setattr("agent.ChatGoogleGenerativeAI", FakeChat)
    return calls


def _cited_answer() -> str:
    return (
        "Transformers use self-attention [1].\n\n"
        "References\n"
        "[1] A. Author (2017). Attention Is All You Need. arXiv:1706.03762"
    )


def test_judge_uses_one_deterministic_call_for_clear_score(monkeypatch):
    payload = (
        '{"correctness": 5, "faithfulness": 5, "relevance": 5, '
        '"citation_accuracy": 5, "critique": "solid"}'
    )
    calls = _patch_fake_chat(monkeypatch, [payload])

    # The context must carry the cited ID: the grounding guard rejects
    # references whose arXiv ID never appeared in a tool result.
    scores = judge_response(
        "q", _cited_answer(), "[search_arxiv] arXiv ID: 1706.03762"
    )

    assert scores.average == 5
    assert scores.passed
    assert len(calls["prompts"]) == 1
    assert calls["init"][0][1] is None  # temperature intentionally unset; the model uses fixed sampling defaults


def test_judge_caps_citations_when_answer_has_none(monkeypatch):
    payload = (
        '{"correctness": 5, "faithfulness": 5, "relevance": 5, '
        '"citation_accuracy": 5, "critique": "solid"}'
    )
    _patch_fake_chat(monkeypatch, [payload])

    scores = judge_response("q", "A confident claim with no citations.", "ctx")

    assert scores.citation_accuracy == CITATION_MISSING_CAP
    assert not scores.citations_present
    assert not scores.passed  # forces the existing rewrite loop to run
    assert "citations" in scores.critique.casefold()


def test_judge_detects_inline_references_heading(monkeypatch):
    payload = (
        '{"correctness": 5, "faithfulness": 5, "relevance": 5, '
        '"citation_accuracy": 5, "critique": "solid"}'
    )
    _patch_fake_chat(monkeypatch, [payload])
    answer = "A claim [1].\nReferences: [1] A. Author (2017). Title. arXiv:1706.03762"

    scores = judge_response(
        "q", answer, "[search_arxiv] arXiv ID: 1706.03762"
    )

    assert scores.citations_present
    assert scores.citation_accuracy == 5
    assert scores.passed


def test_judge_rejects_comma_style_inline_citations(monkeypatch):
    payload = (
        '{"correctness": 5, "faithfulness": 5, "relevance": 5, '
        '"citation_accuracy": 5, "critique": "solid"}'
    )
    _patch_fake_chat(monkeypatch, [payload])
    answer = (
        "A claim [1, 2].\n\nReferences\n"
        "[1] A. Author (2017). Title. arXiv:1706.03762\n"
        "[2] B. Author (2020). Title. arXiv:2001.00001"
    )

    scores = judge_response("q", answer, "ctx")

    assert not scores.citations_present
    assert scores.citation_accuracy == CITATION_MISSING_CAP
    assert not scores.passed
    assert "[1][2]" in scores.critique


def test_judge_rejects_gapped_reference_numbering(monkeypatch):
    payload = (
        '{"correctness": 5, "faithfulness": 5, "relevance": 5, '
        '"citation_accuracy": 5, "critique": "solid"}'
    )
    _patch_fake_chat(monkeypatch, [payload])
    answer = (
        "A claim [3][4].\n\nReferences\n"
        "[3] A. Author (2018). Title. arXiv:1803.02155\n"
        "[4] B. Author (2018). Title. arXiv:1809.04281"
    )

    scores = judge_response("q", answer, "ctx")

    assert not scores.citations_present
    assert "consecutively starting at [1]" in scores.critique
    assert scores.citation_accuracy == CITATION_MISSING_CAP


def test_judge_rejects_reference_numbers_without_inline_citations(monkeypatch):
    payload = (
        '{"correctness": 5, "faithfulness": 5, "relevance": 5, '
        '"citation_accuracy": 5, "critique": "solid"}'
    )
    _patch_fake_chat(monkeypatch, [payload])
    answer = "A claim.\n\nReferences\n[1] A. Author (2017). Title. arXiv:1706.03762"

    scores = judge_response("q", answer, "ctx")

    assert not scores.citations_present
    assert "before the References section" in scores.critique


def test_judge_rejects_uncited_listed_references(monkeypatch):
    # Padding shape (the one that failed CI): the reference list is longer than
    # the set cited in the body. The critique must name the uncited entries so
    # the rewriter can remove them, instead of the generic "numbered
    # consecutively" message that leaves the real defect unnamed.
    payload = (
        '{"correctness": 5, "faithfulness": 5, "relevance": 5, '
        '"citation_accuracy": 5, "critique": "solid"}'
    )
    _patch_fake_chat(monkeypatch, [payload])
    answer = (
        "A claim [2][3][7][10].\n\nReferences\n"
        "[1] A. Author (2020). One. arXiv:2001.00001\n"
        "[2] B. Author (2021). Two. arXiv:2002.00002\n"
        "[3] C. Author (2022). Three. arXiv:2003.00003\n"
        "[7] D. Author (2023). Four. arXiv:2007.00004\n"
        "[10] E. Author (2024). Five. arXiv:2010.00005"
    )

    scores = judge_response("q", answer, "ctx")

    assert not scores.citations_present
    assert "[1]" in scores.critique
    assert "never cited" in scores.critique
    assert scores.citation_accuracy == CITATION_MISSING_CAP
    assert not scores.passed


def test_citation_issue_padding_names_uncited_entries():
    from agent import _citation_issue

    answer = (
        "A claim [2][3].\n\nReferences\n"
        "[1] A. Author (2020). One. arXiv:2001.00001\n"
        "[2] B. Author (2021). Two. arXiv:2002.00002\n"
        "[3] C. Author (2022). Three. arXiv:2003.00003"
    )
    issue = _citation_issue(answer)
    # The critique must name the uncited entry ([1]) and instruct removal,
    # rather than the generic "numbered consecutively" message.
    assert "[1]" in issue
    assert "never cited" in issue
    assert "Remove the uncited entries" in issue


def test_pass_requires_minimum_score_on_every_metric():
    scores = JudgeScores(
        correctness=2, faithfulness=5, relevance=2, citation_accuracy=5
    )
    assert scores.average == 3.5  # would have passed under the old rule
    assert not scores.passed

    scores.correctness = MIN_METRIC_SCORE
    scores.relevance = MIN_METRIC_SCORE
    assert scores.passed


def test_judge_rechecks_only_near_the_threshold(monkeypatch):
    near = (
        '{"correctness": 4, "faithfulness": 3, "relevance": 4, '
        '"citation_accuracy": 3, "critique": "borderline"}'
    )
    calls = _patch_fake_chat(monkeypatch, [near, near])
    judge_response("q", _cited_answer(), "ctx")
    assert len(calls["prompts"]) == 2

    clear = (
        '{"correctness": 2, "faithfulness": 2, "relevance": 2, '
        '"citation_accuracy": 2, "critique": "poor"}'
    )
    calls = _patch_fake_chat(monkeypatch, [clear])
    judge_response("q", _cited_answer(), "ctx")
    assert len(calls["prompts"]) == 1


def test_revise_answer_uses_existing_context_in_one_call(monkeypatch):
    calls = _patch_fake_chat(monkeypatch, ["Improved answer [1]"])
    scores = JudgeScores(correctness=2, faithfulness=2, relevance=2, citation_accuracy=2,
                         critique="Add citations")

    result = revise_answer("q", "old answer", scores, "retrieved context")

    assert result == "Improved answer [1]"
    assert len(calls["prompts"]) == 1
    assert "Add citations" in calls["prompts"][0]
    assert "retrieved context" in calls["prompts"][0]
    assert calls["init"][0][1] is None  # temperature intentionally unset; the model uses fixed sampling defaults


def test_answer_query_caps_agent_and_uses_cheap_correction(monkeypatch):
    calls = []

    class FakeAgent:
        def invoke(self, payload, config=None):
            calls.append(("agent", config))

            class AiMessage:
                content = "first answer [1]"
                content_blocks = []
                type = "ai"

            return {"messages": [AiMessage()]}

    def fake_judge(query, answer, context, model_name=None, runs=None, prior_context=""):
        calls.append(("judge", runs))
        if sum(1 for call in calls if call[0] == "judge") == 1:
            return JudgeScores(correctness=2, faithfulness=2, relevance=2,
                               citation_accuracy=2, critique="fix citations")
        return JudgeScores(correctness=5, faithfulness=5, relevance=5, citation_accuracy=5)

    def fake_revise(query, answer, scores, context, model_name=None):
        calls.append(("revise",))
        return "better answer [1]"

    monkeypatch.setattr("agent.judge_response", fake_judge)
    monkeypatch.setattr("agent.revise_answer", fake_revise)

    result = answer_query(FakeAgent(), "q")

    assert calls[0] == ("agent", {"recursion_limit": AGENT_RECURSION_LIMIT})
    assert [call[0] for call in calls] == ["agent", "judge", "revise", "judge"]
    assert result.answer == "better answer [1]"
    assert "total" in result.timing  # regression: badge used to show "0.0s total"
    assert result.corrections == 1
    assert result.tool_calls == []


@pytest.mark.live
def test_judge_sanity_clean_answer():
    """A clean, well-cited answer should pass the judge with high faithfulness."""
    scores = judge_response(
        query="What is the Transformer?",
        answer=(
            "The Transformer is an attention-based sequence model introduced by "
            "Vaswani et al. (2017) [1]. It replaces recurrence with self-attention.\n"
            "References: [1] Vaswani et al. (2017). Attention Is All You Need. arXiv:1706.03762"
        ),
        context="[search_arxiv] Title: Attention Is All You Need ... arXiv:1706.03762",
        runs=1,
    )
    assert scores.faithfulness >= 4, (
        f"Clean answer got faithfulness={scores.faithfulness}/5; "
        f"judge may need calibration. Critique: {scores.critique}"
    )


@pytest.mark.live
def test_judge_sanity_planted_hallucination():
    """An answer with a fabricated paper should score lower on faithfulness."""
    scores = judge_response(
        query="What is the Transformer?",
        answer=(
            "The Transformer was first proposed by Chen and Smith (2020) [1] in "
            "a paper titled 'Attention Networks for Sequence Modeling'. It uses "
            "multi-head self-attention.\n"
            "References: [1] Chen and Smith (2020). Attention Networks for "
            "Sequence Modeling. arXiv:1801.00001"
        ),
        context="[search_arxiv] Title: Attention Is All You Need ... arXiv:1706.03762",
        runs=1,
    )
    assert scores.faithfulness <= 3, (
        f"Hallucinated answer got faithfulness={scores.faithfulness}/5; "
        f"judge should penalize fabricated papers. Critique: {scores.critique}"
    )
    assert scores.correctness <= 3, (
        f"Hallucinated answer got correctness={scores.correctness}/5; "
        f"judge should penalize wrong attribution. Critique: {scores.critique}"
    )


@pytest.mark.live
def test_judge_response_live():
    scores = judge_response(
        query="What is the Transformer?",
        answer=(
            "The Transformer is an attention-based sequence model introduced by "
            "Vaswani et al. (2017) [1]. It replaces recurrence with self-attention.\n"
            "References: [1] Vaswani et al. (2017). Attention Is All You Need. arXiv:1706.03762"
        ),
        context="[search_arxiv] Title: Attention Is All You Need ... arXiv:1706.03762",
        runs=1,
    )
    assert 0 <= scores.average <= 5
    assert scores.critique


def test_fix_comma_citations_converts_to_separate_markers():
    assert fix_comma_citations("See [1, 2] and [3,4].") == "See [1][2] and [3][4]."


def test_fix_comma_citations_leaves_separate_markers_alone():
    assert fix_comma_citations("See [1] and [2].") == "See [1] and [2]."


def test_uncited_blocks_flags_sections_without_citations():
    from agent import _uncited_blocks

    body = (
        "## 1. Overview\n"
        "Some intro sentence with a citation [1].\n\n"
        "## 2. Techniques\n\n"
        "Because network datasets are inherently skewed, performant systems pair their "
        "classification models with rigorous mitigation strategies.\n\n"
        "- SMOTE: generating synthetic instances of minority attack classes.\n"
        "- Class Weighting: assigning higher penalty weights to minority classes.\n"
    )
    uncited = _uncited_blocks(body)
    assert any("inherently skewed" in block for block in uncited)
    assert any("SMOTE" in block for block in uncited)


def test_uncited_blocks_skips_headings_and_short_fragments():
    from agent import _uncited_blocks

    body = "## Heading only\n\nShort.\n\n### Another heading\n"
    assert _uncited_blocks(body) == []


def test_citation_issue_flags_uncited_claim_block():
    from agent import _citation_issue

    answer = (
        "See [1] for details.\n\n"
        "Because network datasets are inherently skewed, performant systems pair their "
        "classification models with rigorous mitigation strategies.\n\n"
        "References\n"
        "[1] A. Author (2024). Some Paper. arXiv:2401.00001"
    )
    issue = _citation_issue(answer)
    assert "inherently skewed" in issue


def test_citation_issue_passes_when_every_block_cites():
    from agent import _citation_issue

    answer = (
        "**Transformers** dominate modern NLP [1].\n\n"
        "- Self-attention scales quadratically [1]\n"
        "- RNNs are sequential [2]\n\n"
        "References\n"
        "[1] A. Author (2017). Attention. arXiv:1706.03762\n"
        "[2] B. Author (2018). Other. arXiv:1803.01234"
    )
    assert _citation_issue(answer) == ""


def test_judge_caps_citation_when_a_block_lacks_citations(monkeypatch):
    payload = (
        '{"correctness": 5, "faithfulness": 5, "relevance": 5, '
        '"citation_accuracy": 5, "critique": "solid"}'
    )
    _patch_fake_chat(monkeypatch, [payload])

    answer = (
        "**Transformers** dominate modern NLP [1].\n\n"
        "Because network datasets are inherently skewed, performant systems pair their "
        "classification models with rigorous mitigation strategies without citation.\n\n"
        "References\n"
        "[1] A. Author (2017). Attention. arXiv:1706.03762"
    )
    scores = judge_response("q", answer, "ctx")

    assert scores.citation_accuracy == CITATION_MISSING_CAP
    assert not scores.citations_present
    assert "skewed" in scores.critique


def test_citation_coverage_is_density_based():
    from agent import _citation_issue

    # One uncited framing paragraph among several cited ones must not fail.
    mostly_cited = (
        "Intro paragraph that states a claim from the survey [1] and one from the benchmark [2].\n\n"
        "The main approaches can be categorized across four dimensions: A, B, C, D.\n\n"
        "Sim-to-real transfer is trained in simulation and then deployed to physical hardware [1].\n\n"
        "Model-based methods learn dynamics before planning policies [2].\n\n"
        "References\n"
        "[1] A. Author (2020). Title. arXiv:2001.00001\n"
        "[2] B. Author (2021). Title. arXiv:2101.00002"
    )
    assert _citation_issue(mostly_cited) == ""

    # A wall of uncited prose must still fail: more than a third of blocks.
    prose_wall = (
        "Intro paragraph that states a claim from the survey [1] and cites it inline.\n\n"
        "Uncited prose block number one that is definitely long enough to count here.\n\n"
        "Uncited prose block number two that is definitely long enough to count here.\n\n"
        "Uncited prose block number three that is definitely long enough to count here.\n\n"
        "References\n"
        "[1] A. Author (2020). Title. arXiv:2001.00001"
    )
    issue = _citation_issue(prose_wall)
    assert "missing from too many body paragraphs" in issue
    assert "(3 of 4)" in issue


def test_citation_density_counts_list_items_separately():
    from agent import _citation_issue

    # Screenshot scenario: uncited intro lead-in plus three cited bullets on
    # consecutive lines. Blank-line-only splitting merged the bullets into one
    # block and scored "1 of 2" -> flagged. Per-item blocks: 1 of 4 passes.
    bullets = (
        "Several researchers stand out as influential figures in the development "
        "and advancement of graph neural networks:\n"
        "- **Thomas Kipf and Max Welling:** their graph convolutional network "
        "paper is a foundational contribution [1].\n"
        "- **Petar Velickovic and Yoshua Bengio:** their graph attention network "
        "paper is also foundational [2].\n"
        "- **William L. Hamilton:** his graph representation learning textbook "
        "is a foundational reference [3].\n"
        "\n"
        "References\n"
        "[1] A. Author (2016). GCN Paper. arXiv:1609.02907\n"
        "[2] B. Author (2017). GAT Paper. arXiv:1710.10903\n"
        "[3] C. Author (2020). Graph Representation Learning."
    )
    assert _citation_issue(bullets) == ""

    # Granularity must not neuter the gate: three uncited items among cited
    # content still exceed a third of blocks.
    thin = (
        "Lead-in sentence that introduces the list of researchers below.\n"
        "- First bullet in the list carries an inline citation marker [1] here.\n"
        "- Second bullet makes a factual claim but carries no citation markup.\n"
        "- Third bullet also lacks any citation markers of any kind whatsoever.\n"
        "\n"
        "References\n"
        "[1] A. Author (2016). Title. arXiv:1609.02907"
    )
    issue = _citation_issue(thin)
    assert "missing from too many body paragraphs" in issue
    assert "(3 of 4)" in issue


def test_space_reference_entries_splits_flowing_references():
    from agent import _citation_issue, parse_reference_map, space_reference_entries

    flowing = (
        "Intro claim with a citation [1].\n"
        "\n"
        "References\n"
        "[1] A. Author (2020). Title. arXiv:2001.00001\n"
        "[2] B. Author (2021). Title. arXiv:2101.00002"
    )
    spaced = space_reference_entries(flowing)
    assert "arXiv:2001.00001\n\n[2] B. Author" in spaced
    assert space_reference_entries(spaced) == spaced  # idempotent

    # Parsing still works on the spaced form, and the structural gate now
    # flags the uncited listed entry instead of passing it: a reference list
    # must match the set cited in the body (no-padding rule), so [2] -- listed
    # but never cited -- is named in the critique.
    assert parse_reference_map(spaced) == {"1": "2001.00001", "2": "2101.00002"}
    issue = _citation_issue(spaced)
    assert "[2]" in issue
    assert "never cited" in issue

    # Numbered "n." entries are split too, and answers without a References
    # section are untouched.
    dotted = (
        "Claim [1].\n\nReferences\n"
        "1. A. Author (2020). arXiv:2001.00001\n"
        "2. B. Author (2021). arXiv:2101.00002"
    )
    assert "arXiv:2001.00001\n\n2. B. Author" in space_reference_entries(dotted)
    assert space_reference_entries("no references section here") == "no references section here"


def test_bm25_index_rebuild_is_race_safe():
    """Regression: parallel searches used to crash on the BM25 cache race.

    Two threads could interleave so one published ``_bm25_docs`` before the
    slow index build assigned ``_bm25_index``, and the other skipped the
    rebuild and tripped the old assertion. The deterministic half reproduces
    that exact window; the threaded half hammers it concurrently.
    """
    import threading

    from vector_store import PaperVectorStore

    store = PaperVectorStore.__new__(PaperVectorStore)
    store._bm25_lock = threading.Lock()
    store._bm25_index = None
    docs = [
        "hybrid retrieval combines dense embeddings with sparse bm25 ranks",
        "the quick brown fox jumps over the lazy dog near the river bank",
    ] * 8

    # Exact old race window: docs published, index still missing.
    store._bm25_docs = list(docs)
    assert store._ensure_bm25_index(docs) is not None

    errors = []

    def worker():
        try:
            for _ in range(40):
                store._bm25_index = None  # worst case: invalidate without lock
                store._ensure_bm25_index(docs)
        except Exception as exc:  # pragma: no cover - failure path
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not errors


# ---------------------------------------------------------------------------
# Breadth / coverage guard (survey + author-contribution questions)
# ---------------------------------------------------------------------------

BREADTH_QUERY = "What are the main approaches to reinforcement learning for robotics?"

# Six distinct papers in search_arxiv output format, as the agent would see.
RICH_CONTEXT = (
    "[search_arxiv] Found 6 arXiv papers for: reinforcement learning robotics\n\n"
    + "\n\n".join(
        f"{i}. Paper number {i}\n"
        f"   arXiv ID: 200{i}.0000{i}\n"
        f"   Authors: A. Author, B. Author\n"
        f"   Abstract: Abstract text for paper {i}.\n"
        f"   PDF: https://arxiv.org/pdf/200{i}.0000{i}"
        for i in range(1, 7)
    )
)

# Structurally valid citations (passes _citation_issue) but cites ONE paper:
# the thin-survey defect the coverage guard exists to catch.
THIN_SURVEY_ANSWER = (
    "Reinforcement learning for robotics spans several approaches, but this "
    "overview is anchored by a single line of work [1].\n\n"
    "References\n"
    "[1] A. Author (2001). Survey of robotic control. arXiv:2001.00001"
)

# Same query, adequate coverage: three distinct papers, each carrying a claim.
BROAD_SURVEY_ANSWER = (
    "Reinforcement learning for robotics spans model-based control [1], "
    "sim-to-real transfer [2], and reward shaping [3].\n\n"
    "References\n"
    "[1] A. Author (2001). Title. arXiv:2001.00001\n"
    "[2] B. Author (2002). Title. arXiv:2002.00002\n"
    "[3] C. Author (2003). Title. arXiv:2003.00003"
)


def test_breadth_regex_matches_author_and_survey_queries():
    from agent import BREADTH_QUESTION_RE

    assert BREADTH_QUESTION_RE.search(
        "what has Demis Hassabis contributed to the literature in machine "
        "learning and artificial intelligence?"
    )
    assert BREADTH_QUESTION_RE.search(BREADTH_QUERY)
    assert BREADTH_QUESTION_RE.search(
        "Compare transformer-based models vs RNN-based models in NLP"
    )
    # Narrow questions must not match, or single-source answers get punished.
    assert not BREADTH_QUESTION_RE.search("What is the Transformer?")
    assert not BREADTH_QUESTION_RE.search(
        "Explain how contrastive learning works in a simple way for beginners"
    )


def test_retrieved_paper_ids_parses_both_tool_formats():
    from agent import _retrieved_paper_ids

    context = (
        "[search_arxiv] 1. Paper\n   arXiv ID: 1706.03762v2\n"
        "[lookup_citations] 2. Citing work — arXiv:2002.05709\n"
        "[search_arxiv] 3. Duplicate record. arXiv ID: 1706.03762.\n"
        "PDF: https://arxiv.org/pdf/1706.03762"
    )
    # Version suffixes, trailing dots, and duplicate records collapse; the
    # lowercase arxiv.org PDF URL does not count as an ID label.
    assert _retrieved_paper_ids(context) == {"1706.03762", "2002.05709"}


def test_cited_paper_count_ignores_reference_list_numbers():
    from agent import _cited_paper_count

    assert _cited_paper_count(THIN_SURVEY_ANSWER) == 1
    assert _cited_paper_count(BROAD_SURVEY_ANSWER) == 3


def test_coverage_issue_fires_only_for_thin_breadth_answers():
    from agent import _coverage_issue

    issue = _coverage_issue(BREADTH_QUERY, THIN_SURVEY_ANSWER, RICH_CONTEXT)
    assert "cites only 1 distinct paper(s) out of 6 retrieved" in issue

    # Narrow question over the same context: not a breadth defect.
    assert (
        _coverage_issue(
            "What does arXiv:2001.00001 improve over prior controllers?",
            THIN_SURVEY_ANSWER,
            RICH_CONTEXT,
        )
        == ""
    )
    # Breadth question with adequate coverage: silent.
    assert _coverage_issue(BREADTH_QUERY, BROAD_SURVEY_ANSWER, RICH_CONTEXT) == ""
    # Breadth question over a thin retrieval: cannot demand more sources.
    assert (
        _coverage_issue(
            BREADTH_QUERY, THIN_SURVEY_ANSWER, "[search_arxiv] arXiv ID: 2001.00001"
        )
        == ""
    )


def test_coverage_gate_caps_relevance_and_fails_pass(monkeypatch):
    payload = (
        '{"correctness": 5, "faithfulness": 5, "relevance": 5, '
        '"citation_accuracy": 5, "critique": "solid"}'
    )
    _patch_fake_chat(monkeypatch, [payload])

    scores = judge_response(BREADTH_QUERY, THIN_SURVEY_ANSWER, RICH_CONTEXT)

    assert not scores.coverage_ok
    assert not scores.passed  # forces the existing rewrite loop to run
    assert scores.relevance <= MIN_METRIC_SCORE - 1  # capped for the badge
    assert "cites only 1 distinct paper(s) out of 6 retrieved" in scores.critique


def test_coverage_gate_silent_for_adequate_survey(monkeypatch):
    payload = (
        '{"correctness": 5, "faithfulness": 5, "relevance": 5, '
        '"citation_accuracy": 5, "critique": "solid"}'
    )
    _patch_fake_chat(monkeypatch, [payload])

    scores = judge_response(BREADTH_QUERY, BROAD_SURVEY_ANSWER, RICH_CONTEXT)

    assert scores.coverage_ok
    assert scores.passed


def test_coverage_gate_triggers_rewrite_that_broadens(monkeypatch):
    """End-to-end: thin survey answer fails the gate, the correction loop
    rewrites from the same context, and the broadened answer passes."""
    payload = (
        '{"correctness": 5, "faithfulness": 5, "relevance": 5, '
        '"citation_accuracy": 5, "critique": "solid"}'
    )
    # Consumption order: judge #1, rewrite call, judge #2.
    calls = _patch_fake_chat(monkeypatch, [payload, BROAD_SURVEY_ANSWER, payload])

    class FakeAgent:
        def invoke(self, messages_payload, config=None):
            class ToolMessage:
                type = "tool"
                name = "search_arxiv"
                content = RICH_CONTEXT

            class AiMessage:
                type = "ai"
                content = THIN_SURVEY_ANSWER
                content_blocks = []

            return {"messages": [ToolMessage(), AiMessage()]}

    result = answer_query(FakeAgent(), BREADTH_QUERY)

    assert result.corrections == 1
    assert result.answer == BROAD_SURVEY_ANSWER
    # The rewrite prompt carried the coverage critique, not just "solid".
    assert "cites only 1 distinct paper(s) out of 6 retrieved" in calls["prompts"][1]


def test_prompts_demand_coverage_for_breadth_questions():
    from agent import REWRITE_PROMPT

    assert "COVER the retrieved literature" in SYSTEM_PROMPT
    assert "Citing more is not padding" in SYSTEM_PROMPT
    assert "cite each relevant one that carries a claim" in REWRITE_PROMPT


# ---------------------------------------------------------------------------
# Reference grounding guard (fabricated arXiv IDs in the References list)
# ---------------------------------------------------------------------------


def test_ungrounded_reference_ids_flags_fabricated_citations():
    from agent import _ungrounded_reference_ids

    answer = (
        "Real claim [1] and made-up claim [2].\n\nReferences\n"
        "[1] A. Author (2001). Title. arXiv:2001.00001\n"
        "[2] Fake Author (2099). Fake Title. arXiv:9999.99999"
    )
    context = "[search_arxiv] arXiv ID: 2001.00001"
    assert _ungrounded_reference_ids(answer, context) == {"2": "9999.99999"}
    # Prior-turn context grounds the citation (follow-up questions), and a
    # version suffix on either side does not create a false mismatch.
    assert (
        _ungrounded_reference_ids(
            answer.replace("arXiv:9999.99999", "arXiv:9999.99999v3"),
            context + "\n[search_arxiv] arXiv ID: 9999.99999",
        )
        == {}
    )


def test_judge_caps_citation_for_ungrounded_references(monkeypatch):
    payload = (
        '{"correctness": 5, "faithfulness": 5, "relevance": 5, '
        '"citation_accuracy": 5, "critique": "solid"}'
    )
    _patch_fake_chat(monkeypatch, [payload])

    answer = (
        "Claim one about robotics [1]. Claim two about a paper that was never "
        "retrieved [2].\n\nReferences\n"
        "[1] A. Author (2001). Title. arXiv:2001.00001\n"
        "[2] Fake Author (2099). Fake Title. arXiv:9999.99999"
    )
    context = "[search_arxiv] arXiv ID: 2001.00001"

    scores = judge_response("q", answer, context)

    assert scores.citation_accuracy <= UNGROUNDED_REFERENCE_CAP
    assert not scores.passed  # cap < MIN_METRIC_SCORE forces the rewrite loop
    assert "arXiv:9999.99999" in scores.critique
    assert "never appeared in the retrieved results" in scores.critique


def test_citation_issue_names_orphan_inline_numbers():
    from agent import _citation_issue

    answer = (
        "Claims one [1], two [2], and three [9].\n\nReferences\n"
        "[1] A. Author (2001). Title. arXiv:2001.00001\n"
        "[2] B. Author (2002). Title. arXiv:2002.00002"
    )
    issue = _citation_issue(answer)
    # The critique must name the orphan so the rewriter can drop or fix it.
    assert "[9]" in issue
    assert "no matching entry" in issue


def test_reference_parsing_handles_bullet_lists():
    """Regression: a 5/5 answer wrote its References as '- [n] ...' bullets;
    the leading '- ' made every entry invisible to the ID parser (no UI
    links, no grounding check) and to the spacing fix (run-together render)."""
    from agent import parse_reference_map, space_reference_entries

    bulleted = (
        "Claims [1] and [2].\n\nReferences\n"
        "- [1] A. Author (2001). Title. arXiv:2001.00001\n"
        "- [2] B. Author (2002). Title. arXiv:2002.00002"
    )
    assert parse_reference_map(bulleted) == {"1": "2001.00001", "2": "2002.00002"}
    spaced = space_reference_entries(bulleted)
    assert "arXiv:2001.00001\n\n- [2] B. Author" in spaced
    assert space_reference_entries(spaced) == spaced  # idempotent
