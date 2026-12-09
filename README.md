# Academic Research Assistant

A RAG agent that answers CS/AI literature questions using arXiv and OpenAlex,
with full-text retrieval over locally indexed PDFs and an AI-as-a-judge
evaluation loop.

## Architecture

```
User query
   │
   ▼
Research agent (LangChain create_agent, Gemini)
   │  tools:
   │   • search_arxiv            – arXiv Atom API (AND of terms; recent first, historical auto-expand)
   │   • get_paper               – paper metadata + abstract by arXiv ID
   │   • index_paper             – download PDF → extract (pdf_extract.py) → chunk → embed
   │   • search_library          – hybrid retrieval (vector_store.py: MiniLM + BM25, RRF, per-paper cap)
   │   • lookup_citations        – OpenAlex citing works (arXiv IDs for direct follow-up)
   │   • find_influential_papers – OpenAlex top-cited works for importance/history questions
   ▼
Answer with [n] inline citations + References section
   │
   ▼
Judge model (temperature 0, 1 call; a 2nd only if the score is near 3.5)
   scores: correctness / faithfulness / relevance / citation_accuracy (0–5)
   │  no [n] in body / References / comma-style [1, 2] → citation score capped at 1
   │  avg < 3.5, any metric < 3, or flagged → one grounded rewrite from critique + context, re-score once
   ▼
EvaluatedAnswer (answer + scores + tool-call log)
```

## Modules

| File | Role |
| --- | --- |
| `arxiv_api.py` | arXiv Atom API client: stopword-filtered AND-of-terms queries with bounded relaxation, throttling (3 s spacing), retries, disk cache, PDF download, ID normalization, client-side recency filter with older-paper fallback and diagnostics |
| `pdf_extract.py` | pypdf text extraction + heading-aware chunking with overlap |
| `vector_store.py` | Chroma persistence, MiniLM-L6-v2 embeddings, hybrid semantic + BM25 search fused by reciprocal rank fusion; per-paper cap (default 3 chunks, backfilled to k) so one verbose paper cannot own the whole context |
| `tools.py` | The six agent tool callables (OpenAlex powers citation lookup and influence ranking, both returning arXiv IDs; arXiv DOIs are registered with DataCite, not Crossref) |
| `agent.py` | Agent construction (capped tool loop), deterministic judge with threshold-aware recheck, single-call self-correction, demo |
| `frontend/app.py` | Streamlit chat UI: session chat memory, progress stages, judge scores/critique/retrieval trace, per-answer re-evaluation, per-answer PDF export |
| `pdf_export.py` | Renders the agent's answer (+ References) as a printable PDF with reportlab; per-answer download button in the UI |
| `test_agent.py` | Unit + live tests for every layer |
| `test_scenarios.py` | 5 literature scenarios + 2 red-team scenarios, end-to-end, asserting avg judge score ≥ 3.5 |

## Setup

All commands below assume you are in the repo root (the folder containing
`agent.py`, `frontend/`, `requirements.txt`, etc.).

```bash
# Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Create a .env file in the repo root (gitignored):
#   GOOGLE_API_KEY=your-key-here
#   OPENALEX_MAILTO=you@example.edu   # optional: OpenAlex polite pool
#   JUDGE_MODEL=google_genai:gemini-3.5-flash-lite   # optional: override judge model
```

The `GOOGLE_API_KEY` is required for the agent, judge, and demo. Get one from
the [Google AI Studio](https://aistudio.google.com/apikey).

## Running

```bash
# Start the chat UI, then open http://localhost:8501
streamlit run frontend/app.py

# Full demo: the 5 sample queries, each judged once (twice if borderline) and corrected if needed
python3 agent.py

# Offline tests only (no network / API key required)
pytest test_agent.py -m "not live"

# Everything (live tests hit arXiv, OpenAlex, and the LLM)
pytest test_agent.py

# The five literature scenarios + two red-team scenarios, end-to-end
pytest test_scenarios.py -m live
```

## Chat interface

To open the chat UI:

1. From the repo root, run `streamlit run frontend/app.py`.
2. Open **http://localhost:8501** in your browser (Streamlit also prints this
   URL in the terminal).
3. Ensure the repo-root `.env` contains `GOOGLE_API_KEY` — the app loads it
   automatically. Without it, the page shows a setup
   message instead of the chat box.
4. On first load the embedding model is downloaded and the paper library is
   prepared, so allow a few seconds before the chat input appears.
5. Press **Ctrl+C** in the terminal to stop the server. Closing the browser
   tab alone does **not** stop it — the process keeps listening on port 8501
   until you interrupt it. If you closed that terminal, find the process with
   `lsof -i :8501` and stop it with `kill <PID>`. There is no separate backend
   process to shut down.

`frontend/app.py` is a Streamlit chat UI over the same pipeline. It:

- keeps conversation history across turns and passes prior messages to
  `answer_query(history=...)`, so follow-up questions stay contextual;
- displays progress stages ("Searching papers", "Scoring answer", "Rewriting",
  "Re-scoring") through the `on_stage` callback;
- shows each answer's judge badge (pass/flagged, all four metrics and their
  average, correction count), a critique expander, and a retrieval-trace
  expander listing the tool calls made;
- offers a per-answer "Re-evaluate this answer" button that re-runs the judge
  on the stored answer and context;
- loads `.env` from the repo root, builds the agent and paper library once
  per browser session, and shows the indexed chunk count in the sidebar;
- provides starter questions, a "Clear conversation" control, and readable
  errors for a missing API key or an exhausted tool-loop budget.

Cached state lives in `data/` (arXiv response cache, downloaded PDFs, Chroma
collection). Delete it to start fresh; the embedding model is pulled
from the Hugging Face cache on first use.

## Resources

External APIs, libraries, and references used to build this project:

**APIs & data sources**
- [arXiv Atom API](https://info.arxiv.org/help/api/) — paper search, metadata, and PDF download
- [OpenAlex API](https://docs.openalex.org/) — citation lookup and influence ranking (no key required)
- [Google AI Studio](https://aistudio.google.com/apikey) — Gemini API key for the agent and judge models

**Core libraries**
- [LangChain](https://python.langchain.com/docs/) / [LangGraph](https://langchain-ai.github.io/langgraph/) — agent construction and tool-calling loop
- [Chroma](https://docs.trychroma.com/) — persistent vector store for the paper library
- [sentence-transformers](https://www.sbert.net/) — MiniLM-L6-v2 embeddings for semantic search
- [rank-bm25](https://pypi.org/project/rank-bm25/) — BM25 lexical search, fused with vector results via reciprocal rank fusion
- [Streamlit](https://docs.streamlit.io/) — chat UI
- [reportlab](https://docs.reportlab.com/) — PDF export of answers
- [pypdf](https://pypdf.readthedocs.io/) — PDF text extraction

**Models**
- [MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) — embedding model (Hugging Face)
- Gemini (via Google AI Studio) — agent and judge LLM

## Known limitations / next steps

- Latency: the original pipeline (uncapped tool rounds + 3 judge calls, plus
  503-retry backoff) took ~8 minutes per query in earlier testing. The current
  version caps the agent at ~3 tool calls (~6 for detail questions; prompt-level
  soft caps, with a LangGraph recursion limit of 30 as a safety net), judges in
  one deterministic call (a second only when the score is within 0.5 of the 3.5
  threshold), and handles low scores with a single grounded rewrite instead of
  a second tool-using agent run. Benchmarked on 7 scenarios (5 literature + 2
  red-team) with Gemini-3.5-flash-lite:

  | Scenario | Agent | Judge | Rewrite | Total |
  |---|---|---|---|---|
  | RL robotics | 8.2s | 3.6s | — | 11.8s |
  | Transformer vs RNN | 15.5s | 1.5s | — | 17.0s |
  | Attention improvements | 12.5s | 3.1s | — | 15.6s |
  | GNN authors | 9.9s | 2.5s | 2.8s | 23.5s |
  | Contrastive learning | 9.9s | 2.8s | — | 12.7s |
  | Hallucination trap | 17.7s | 0.9s | 3.3s | 24.1s |
  | Off-scope (stocks) | 4.5s | 3.8s | 2.4s | 20.5s |

  Median total: **15.6s** — comfortably within the 30-second target. Agent time
  dominates (arXiv throttling + embedding model); the judge is fast (1–4s).
  LLM call caching, batched
  evaluation, and a faster model remain possible next steps.

- Judge and generator currently share one model; set `JUDGE_MODEL` in `.env`
  (e.g. a stronger Gemini variant) for a less self-biased judge.
- Multi-hop refinement is done by the agent's own tool loop rather than an
  explicit planner; an explicit planner node is a natural next iteration.
- The chat UI is single-process: a long query blocks the page while the
  pipeline runs (progress is shown via the status widget). Per-page
  background jobs would be the next UX step.
- Citation lookup uses OpenAlex's public API (no key required). It resolves
  arXiv IDs directly, ranks citing works by citation count, and includes their
  arXiv IDs when available so they can be indexed directly; the tool still
  retries once on HTTP 429 and reports gracefully when a paper is not indexed.
  Some journal-only works have no arXiv ID and remain metadata-only.
  Set `OPENALEX_MAILTO` in `.env` to join the polite pool.
