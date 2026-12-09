"""Hybrid retrieval over indexed paper text (semantic + keyword, RRF-fused).

Papers are stored in a local Chroma collection as text chunks with metadata
(arXiv ID, title, authors, section). Each query runs both a dense embedding
similarity search and a BM25 keyword search; the two ranked lists are merged
with reciprocal rank fusion so that queries benefit from matching either
wording (semantic) or exact terminology (keyword). A per-paper cap keeps one
verbose paper from crowding every other source out of the top-k results.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
import threading

from chromadb import PersistentClient
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from arxiv_api import ArxivPaper
from pdf_extract import chunk_text

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_PERSIST_DIR = Path(__file__).with_name("data") / "chroma"
TOKEN_PATTERN = re.compile(r"[a-z0-9]+")

# Reciprocal rank fusion constant from the RRF paper (Cormack et al. 2009).
RRF_K = 60

# How many chunks of one paper may occupy the top-k before other papers are
# preferred; backfilled (see PaperVectorStore.search) if needed to fill k.
DEFAULT_MAX_PER_PAPER = 3


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens, used for the BM25 side of the fusion."""
    return TOKEN_PATTERN.findall(text.casefold())


@dataclass(frozen=True)
class RetrievedChunk:
    """A library chunk ranked for a query, with its source paper metadata."""

    text: str
    section: str
    arxiv_id: str
    title: str
    authors: tuple[str, ...]
    published: str
    pdf_url: str
    score: float = 0.0
    semantic_score: float = 0.0
    keyword_score: float = 0.0


class PaperVectorStore:
    """Persisted Chroma-backed library of chunked papers with hybrid search."""

    def __init__(
        self,
        persist_dir: str | Path = DEFAULT_PERSIST_DIR,
        model_name: str = EMBEDDING_MODEL,
    ) -> None:
        persist_dir = Path(persist_dir)
        persist_dir.mkdir(parents=True, exist_ok=True)
        self._client = PersistentClient(path=str(persist_dir))
        self._collection = self._client.get_or_create_collection("papers")
        self._embedder = SentenceTransformer(model_name)
        # BM25 index is rebuilt lazily on first search and cached thereafter.
        # Tool calls run in parallel threads, so cache invalidation and rebuild
        # are lock-protected against concurrent searches.
        self._bm25_lock = threading.Lock()
        self._bm25_index: BM25Okapi | None = None
        self._bm25_docs: list[str] | None = None

    @property
    def chunk_count(self) -> int:
        return self._collection.count()

    def has_paper(self, arxiv_id: str) -> bool:
        """Whether any chunk for this paper is already indexed."""
        existing = self._collection.get(where={"arxiv_id": arxiv_id}, limit=1)
        return bool(existing["ids"])

    def add_paper(self, paper: ArxivPaper, text: str) -> int:
        """Index one paper's text as chunks; returns the number of chunks added.

        Stale chunks from a previous indexing of the same paper are removed
        first, so a shorter re-index cannot leave orphaned chunks retrievable.
        """
        chunks = chunk_text(text)
        if not chunks:
            return 0
        stale = self._collection.get(where={"arxiv_id": paper.arxiv_id})
        stale_ids = stale.get("ids") or []
        if stale_ids:
            self._collection.delete(ids=stale_ids)
        metadata = {
            "arxiv_id": paper.arxiv_id,
            "title": paper.title,
            "authors": "; ".join(paper.authors),
            "published": paper.published,
            "pdf_url": paper.pdf_url,
        }
        self._collection.upsert(
            ids=[f"{paper.arxiv_id}:{index}" for index in range(len(chunks))],
            embeddings=self._embedder.encode(
                [chunk.text for chunk in chunks], normalize_embeddings=True
            ).tolist(),
            documents=[chunk.text for chunk in chunks],
            metadatas=[{**metadata, "section": chunk.section} for chunk in chunks],
        )
        # Invalidate cached BM25 index so the new paper is included.
        with self._bm25_lock:
            self._bm25_index = None
            self._bm25_docs = None
        return len(chunks)

    def search(
        self,
        query: str,
        k: int = 10,
        max_per_paper: int = DEFAULT_MAX_PER_PAPER,
    ) -> list[RetrievedChunk]:
        """Hybridly retrieve the top ``k`` chunks for a query.

        At most ``max_per_paper`` chunks of any single paper are chosen first,
        so one verbose paper cannot crowd every other source out of the
        context. If that leaves fewer than ``k`` results, the next-best chunks
        (possibly from the same paper) backfill the remaining slots, so a
        single-paper library still yields a full ``k`` results.
        """
        total = self.chunk_count
        if total == 0:
            return []

        existing = self._collection.get(include=["documents", "metadatas"])
        documents = existing["documents"]
        metadatas = existing["metadatas"]
        id_to_index = {id_: index for index, id_ in enumerate(existing["ids"])}

        # Dense side: cosine similarity derived from the stored L2 distance.
        # Embeddings are L2-normalized, so d^2 = 2(1 - cos) and cos = 1 - d^2/2.
        semantic = self._collection.query(
            query_embeddings=[self._embedder.encode(query, normalize_embeddings=True).tolist()],
            n_results=min(k * 3, total),
            # ``ids`` is always returned by Chroma; only selectable items here.
            include=["distances"],
        )
        semantic_rank: dict[int, float] = {}
        for id_, distance in zip(semantic["ids"][0], semantic["distances"][0]):
            index = id_to_index.get(id_)
            if index is not None:
                semantic_rank[index] = max(0.0, 1.0 - (distance * distance) / 2.0)

        # Sparse side: BM25 over the whole (small) collection.
        keyword_rank = self._bm25_ranks(query, documents)

        ranked = self._fuse(semantic_rank, keyword_rank, documents, metadatas)
        return self._cap_per_paper(ranked, max(1, k), max_per_paper)

    def _ensure_bm25_index(self, documents: list[str]) -> BM25Okapi:
        """Build and cache the BM25 index if it is stale or absent.

        The whole check-and-build runs under ``_bm25_lock``: tool calls execute
        in parallel threads, and without the lock one thread could publish the
        new ``_bm25_docs`` while another was still inside the slow BM25 build,
        so the second thread would skip the rebuild and find no index.
        """
        with self._bm25_lock:
            if self._bm25_index is None or self._bm25_docs != documents:
                index = BM25Okapi([tokenize(d) for d in documents])
                self._bm25_index = index
                self._bm25_docs = list(documents)
            return self._bm25_index

    def _bm25_ranks(self, query: str, documents: list[str]) -> dict[int, float]:
        """Return BM25 scores, using the cached index when possible."""
        query_terms = tokenize(query)
        if not query_terms or not documents:
            return {}
        index = self._ensure_bm25_index(documents)
        scores = index.get_scores(query_terms)
        # Zero-score documents share no query terms and are not useful context.
        return {
            position: score
            for position, score in enumerate(scores)
            if score > 0
        }

    @staticmethod
    def _fuse(
        semantic_rank: dict[int, float],
        keyword_rank: dict[int, float],
        documents: list[str],
        metadatas: list[dict],
    ) -> list[RetrievedChunk]:
        """Merge ranked lists with reciprocal rank fusion."""

        def rrf(position: int) -> float:
            return 1.0 / (RRF_K + position)

        # Pre-sort once: each index's position in the sorted list is its rank.
        semantic_positions = {
            index: position
            for position, index in enumerate(sorted(semantic_rank, key=semantic_rank.get))
        }
        keyword_positions = {
            index: position
            for position, index in enumerate(sorted(keyword_rank, key=keyword_rank.get))
        }

        fused: dict[int, dict[str, float]] = {}
        for index, similarity in semantic_rank.items():
            slot = fused.setdefault(index, {"semantic": similarity, "keyword": 0.0})
            slot["fusion"] = slot.get("fusion", 0.0) + rrf(semantic_positions[index] + 1)
        for index, score in keyword_rank.items():
            slot = fused.setdefault(index, {"semantic": 0.0, "keyword": score})
            slot["keyword"] = score
            slot["fusion"] = slot.get("fusion", 0.0) + rrf(keyword_positions[index] + 1)

        results = []
        for index, scores in fused.items():
            metadata = metadatas[index]
            results.append(
                RetrievedChunk(
                    text=documents[index],
                    section=metadata.get("section", "body"),
                    arxiv_id=metadata.get("arxiv_id", ""),
                    title=metadata.get("title", ""),
                    authors=tuple(
                        author
                        for author in (metadata.get("authors") or "").split("; ")
                        if author
                    ),
                    published=metadata.get("published", ""),
                    pdf_url=metadata.get("pdf_url", ""),
                    score=scores["fusion"],
                    semantic_score=scores["semantic"],
                    keyword_score=scores["keyword"],
                )
            )
        # Ties in the fused score resolve toward the semantically closer chunk.
        return sorted(results, key=lambda chunk: (-chunk.score, -chunk.semantic_score))

    @staticmethod
    def _cap_per_paper(
        ranked: list[RetrievedChunk], k: int, max_per_paper: int
    ) -> list[RetrievedChunk]:
        """Bound how many of the top slots one paper can take.

        Chunks are taken in rank order, up to ``max_per_paper`` per paper;
        chunks skipped because their paper is already at the cap are kept and
        used to backfill if the capped pass yields fewer than ``k`` results
        (for example when the library holds a single paper). ``max_per_paper
        <= 0`` disables the cap.
        """
        if max_per_paper <= 0:
            return ranked[:k]
        selected: list[RetrievedChunk] = []
        backfill: list[RetrievedChunk] = []
        per_paper: dict[str, int] = {}
        for chunk in ranked:
            if len(selected) >= k:
                break
            seen = per_paper.get(chunk.arxiv_id, 0)
            if seen < max_per_paper:
                per_paper[chunk.arxiv_id] = seen + 1
                selected.append(chunk)
            else:
                backfill.append(chunk)
        selected.extend(backfill[: k - len(selected)])
        return selected

def format_chunks(chunks: list[RetrievedChunk]) -> str:
    """Render retrieved chunks as labeled context for the LLM."""
    if not chunks:
        return "No matching papers were found in the local library."
    blocks = []
    for chunk in chunks:
        authors = ", ".join(chunk.authors) or "Unknown author"
        blocks.append(
            f"[Source: {chunk.title} | {authors} | {chunk.published} | "
            f"section: {chunk.section} | arXiv:{chunk.arxiv_id}]\n{chunk.text}"
        )
    return "\n\n---\n\n".join(blocks)
