# How the Academic Research Assistant works

A plain-language tour of the code for someone who knows Python but not the
specific libraries used here. For the short version, read sections 1–3; sections
4–5 go through each file in detail.

---

## 1. The system in one sentence

You ask a question about CS/AI research; a language model (Gemini) decides which
of six tools to call to find evidence, writes an answer with inline citations,
and a second language-model call scores that answer — rewriting it once if the
score is too low.

```
User question
     │
     ▼
Research agent (Gemini + tools) ──► arXiv metadata / PDFs / local library / OpenAlex
     │                                  (tool results = "evidence")
     ▼
Draft answer with [1], [2] ... and a References list
     │
     ▼
Judge (Gemini, temperature 0) ──► 4 scores (0–5) + critique
     │
     ├─ all metrics ≥ 3, citations valid, average ≥ 3.5 ─► done
     └─ otherwise ─► one rewrite from the same evidence ─► re-score ─► done
```

The output of the whole pipeline is an `EvaluatedAnswer`: the answer text, the
scores, the number of corrections used, the evidence collected, and a short log
of the tool calls.

---

## 2. A walkthrough of one question

Suppose the question is *"What are the main approaches to RL for robotics?"*

1. **`answer_query()`** (`agent.py`) sends the question, plus any earlier chat
   turns, to the agent and tells it to keep working until it has an answer.
2. The agent follows the system prompt: it calls **`search_arxiv`** first. That
   tool searches arXiv, prefers papers from the last five years (falling back
   to older ones if none match), and returns titles, abstracts, authors, dates,
   and PDF links as plain text.
3. If abstracts are not detailed enough, the agent calls **`index_paper`** on
   the best match. That downloads the PDF, extracts its text, splits it into
   sections, and stores it in a local searchable library.
4. The agent calls **`search_library`** to find specific passages (methods,
   results, limitations). If the question were about who cited a paper, it
   would call **`lookup_citations`** instead.
5. The agent writes an answer using bracketed numbers `[1][3]` and a
   `References` section, and only uses facts that appeared in tool results.
6. **`judge_response()`** gets the original question, the draft answer, and all
   the tool results. It asks Gemini to return a small JSON object with four
   scores and a critique. One call is normally enough; if the average lands
   within 0.5 points of the 3.5 pass threshold, it asks once more and averages
   the two.
7. If the answer fails any part of the pass rule — average below 3.5, a metric
   below 3, or invalid citations — **`revise_answer()`** asks the model to
   rewrite it using the critique and the *already collected* evidence — no new
   searching — then the answer is scored once more. The result is
   returned whether or not it passes; a low score is a warning flag, not a hard
   error.

---

## 3. Library cheat sheet

| Library / term | What it actually is | Why this project uses it |
| --- | --- | --- |
| **LangChain** (`langchain`) | A framework for building LLM apps: gives models a list of Python functions ("tools") they can call. | `create_agent()` wires Gemini to the five research tools. |
| **LangGraph** (`langgraph`) | The engine underneath LangChain's agents. It runs a loop: model thinks → calls tool → model thinks again. | Its "recursion limit" is the hard safety net against runaway loops. |
| **langchain-google-genai** | The adapter that talks to Google's Gemini API. | Used for both the answer-generating agent and the judge. |
| **Gemini** | Google's LLM. The model name is set in `agent.py`; `JUDGE_MODEL` in `.env` can override it for judging. | Generates answers, critiques, and scores. |
| **temperature** | A knob controlling how random the model's word choices are. `0` = always pick the most likely word ("greedy"), so repeated calls are stable. | Judge and rewriter use `0` for reproducibility; the answer agent keeps its default for natural prose. |
| **pypdf** | Reads PDF files and returns their text. | Turns downloaded arXiv PDFs into plain text. It is imperfect — tables and equations can come out garbled. |
| **sentence-transformers** | Runs small embedding models locally. The project uses **all-MiniLM-L6-v2**. | Converts text into a list of numbers ("embedding") so semantically similar passages are close together. Runs on your machine, no API key. |
| **embedding / vector search** | Representing text as a point in a high-dimensional space; "similar meaning" ≈ "nearby points". | Finds passages that *mean* the same thing as the query, even with different words. |
| **Chroma** (`chromadb`) | A local database that stores embeddings and finds nearest neighbours. Persists to disk under `final/data/chroma/`. | Long-term memory for indexed paper passages. |
| **BM25** (`rank-bm25`) | A classic keyword-search scoring algorithm (like a simpler TF-IDF). | Finds passages containing exact terms such as "PPO" that semantic search can miss. |
| **RRF** (reciprocal rank fusion) | A simple way to merge two ranked lists: give each result `1 / (60 + rank)` from each list, then add the contributions. | Combines semantic and keyword results so a hit in either list can rise to the top. |
| **requests** | Python's most common HTTP client. | Calls the arXiv Atom API, downloads PDFs, and calls OpenAlex. |
| **tenacity** | A decorator library for retries with backoff. | Retries transient HTTP/LLM failures instead of failing the whole query. |
| **python-dotenv** | Reads `.env` files into environment variables. | Loads `GOOGLE_API_KEY` and the optional `OPENALEX_MAILTO`. |
| **Streamlit** | Turns a Python script into a web app that reruns on every interaction. | Provides the chat page with buttons, expanders, and status updates. |
| **pytest** | Test runner. | Runs offline unit tests and optional live network/API tests, separated by a `@pytest.mark.live` marker. |

Two words that come up a lot:

- **Grounding**: only stating facts supported by retrieved source text. The
  prompts repeatedly tell the model not to invent papers, dates, or results.
- **RAG** (retrieval-augmented generation): the pattern of "look things up
  first, then write the answer" — exactly what this pipeline does.

---

## 4. The pieces, file by file

### `arxiv_api.py` — talking to arXiv

arXiv publishes a public XML feed called the **Atom API**. No API key is
needed, but arXiv asks clients to space out requests, so this module is careful
about being a good citizen.

- **`normalize_arxiv_id()`** strips URLs, prefixes (`arXiv:`), `.pdf`, and
  version suffixes (`v2`) from an ID. `arXiv:1706.03762v2` and a PDF URL both
  become `1706.03762`, so the same paper is not indexed twice.
- **`ArxivPaper`** is a frozen dataclass holding the metadata for one paper
  (ID, title, abstract, authors, dates, categories, PDF URL).
- **`ArxivClient`** owns an HTTP session and three protections:
  - **Throttling**: a lock plus `time.monotonic()` enforces at least 3 seconds
    between API calls, even if tools are called in quick succession.
  - **Retries**: via tenacity, up to 5 attempts with exponentially growing
    waits for server errors (HTTP 5xx).
  - **Disk cache**: each distinct set of query parameters is hashed (SHA-1)
    into a filename like `search_<hash>.json` in `final/data/arxiv_cache/`.
    Repeating a query returns the saved result instantly and avoids hitting
    arXiv again.
- **`search()`** builds an arXiv query as an `AND` of individual terms (e.g.
  `all:graph AND all:neural AND all:networks`), asks for results sorted by
  relevance, then applies the recency cutoff **locally**: when a `since` date is
  given it fetches up to five times as many results and keeps only papers
  published on or after that date. The cutoff is done in Python rather than in
  the API query because arXiv's `submittedDate` range syntax was unreliable in
  testing (intermittent HTTP 500 and rejection of open-ended ranges). Quoting
  the whole query as one phrase was tried first, but natural-language questions
  almost never appear verbatim in metadata, so most searches returned nothing.
- **Older-paper fallback**: if the recency filter removes everything but the
  API did find matches, `search()` returns those older papers instead and
  records `used_fallback=True` on `last_search_stats`. This reuses the already
  fetched entries, so it costs no second HTTP request. `last_search_stats` also
  records the raw match count, which lets the tool explain whether "no results"
  meant *no matches at all* or *matches that were too old*.
- **`get_paper()`** fetches one paper by ID.
- **`download_pdf()`** streams the PDF to a temporary `.part` file and only
  renames it when the download completes, so an interrupted download never
  leaves a half-written PDF that looks valid.

### `pdf_extract.py` — PDFs into retrievable chunks

- **`extract_text()`** uses `pypdf.PdfReader` to pull text from every page and
  join it with blank lines.
- **`chunk_text()`** splits that text into pieces of at most 1,500 characters.
  It starts a new piece at each detected heading ("3.2 Method", "Related
  Work", etc.) using a few heuristics, so every chunk knows which section it
  came from. When a chunk hits the size limit, the last 200 characters are
  carried over into the next chunk (the **overlap**) so a sentence straddling
  the boundary is still findable in both neighbors.
- Each piece becomes a `Chunk(text, section)` — text plus its section label.

### `vector_store.py` — the local paper library and hybrid search

This is the "retrieval" part of RAG.

- On startup, **`PaperVectorStore`** opens (or creates) a Chroma collection
  called `papers` at `final/data/chroma/`, and loads the MiniLM embedding model
  into memory. Chroma writes to disk, so indexed papers survive restarts.
- **`add_paper()`** takes the chunks from `pdf_extract.py`, converts each to an
  embedding, and stores the embedding, the text, and metadata (arXiv ID,
  title, authors, date, section, PDF URL). IDs look like `1706.03762:0`, `:1`,
  …; `upsert` means re-indexing the same paper overwrites its old chunks.
- **`has_paper()`** lets `index_paper` skip work already done.
- **`search()`** runs two searches over the whole collection:
  1. **Semantic**: embed the query and ask Chroma for the nearest stored
     embeddings. Chroma returns a distance; the code converts it to a rough
     similarity score of `max(0, 1 - distance / 2)`.
  2. **Keyword**: build a BM25 index on the fly from all chunk text and score
     the query's lowercase alphanumeric tokens. Results with zero score are
     discarded.
  These two ranked lists are merged by **`_fuse()`** using reciprocal rank
  fusion (`1 / (60 + rank)`, with `RRF_K = 60` taken from the RRF research
  paper). A chunk found by both methods gets both contributions, so it ranks
  higher. Ties are broken in favour of the semantically closer chunk.
- **`format_chunks()`** renders the winning chunks as labelled text blocks
  (`[Source: title | authors | date | section: … | arXiv:…]`) so the LLM can see
  where each passage came from.

The whole collection is loaded into memory for the BM25 pass. That is fine for
a course project with a handful of papers; it would not scale to millions.

### `tools.py` — the six tools the agent can call

`build_tools()` returns six plain Python functions with docstrings. The
docstrings matter: LangChain passes them to the model as the tool descriptions,
so the model reads them to decide when to use each tool.

| Tool | What it does |
| --- | --- |
| `search_arxiv(query, max_results, include_older)` | Searches arXiv with stopword-filtered words as separate terms. If an over-long query matches nothing, it drops trailing words at most twice and reports the relaxed query. Prefers the last five years (leap-day safe) but falls back to older papers, labelled as such, when nothing recent matches. Historical questions ("last 25 years") search all years automatically; `include_older=True` forces that for any query. |
| `get_paper(arxiv_id)` | Returns one paper's metadata and abstract. |
| `index_paper(arxiv_id)` | Downloads the PDF, extracts and chunks the text, and adds it to the local library. Reports how many chunks were indexed. |
| `search_library(query, max_results)` | Runs the hybrid search over indexed papers and returns labelled passages. |
| `lookup_citations(arxiv_id)` | Finds influential papers that cite a given arXiv paper; returns titles, authors, years, and arXiv IDs when available, ranked by citation count. |
| `find_influential_papers(topic, max_results)` | Ranks the most-cited works on a topic via OpenAlex, with authors, years, citation counts, and arXiv IDs. This is the tool for "most important / foundational / landmark papers" questions that arXiv keyword search cannot answer. |

Notes on the design:

- **Tools return strings, not exceptions or objects.** If arXiv is down or an
  ID is malformed, the tool returns a sentence like `"arXiv search failed: …"`.
  The model can read that and adjust its query instead of the whole run
  crashing. `search_arxiv` also distinguishes "no matches at all" from "matches
  that were filtered out for age", so the agent is not stuck retrying broader
  phrases when the real problem was the five-year cutoff.
- **Why OpenAlex for citations.** OpenAlex is an academic citation graph: it
  resolves `ARXIV:1706.03762` directly, so no DOI lookup is needed, and it can
  list citing works. Crossref and DataCite are DOI registries — they tell you
  who owns a DOI, not which papers cite it (and arXiv DOIs are registered with
  DataCite, not Crossref).
- **The lookup takes two HTTP calls**: first resolve the arXiv ID to an
  OpenAlex work ID, then query `/works?filter=cites:<id>&sort=cited_by_count:desc`
  for up to 15 citing papers, requesting the `ids` field so arXiv IDs survive,
  and removing duplicate titles in favour of records that have an ID. It retries
  once after a 429 (rate limit) and reports gracefully if the paper is not
  indexed. An
  optional `OPENALEX_MAILTO` in `.env` opts into OpenAlex's faster "polite
  pool"; it is read at call time so `.env` loading order does not matter.

### `agent.py` — the brain, the judge, and the correction loop

**Building the agent.** `create_research_agent()` makes an `ArxivClient` and a
`PaperVectorStore` (unless you inject your own, which the tests do), builds the
six tools, and passes them to LangChain's `create_agent()` along with a
`SYSTEM_PROMPT`.

**The system prompt** does three jobs:

1. Lists the capabilities and the tools.
2. Suggests an economical strategy — start with one arXiv search, but use
   `find_influential_papers` first for importance/history questions, prefer
   citations for follow-up questions, and retry a search only if the
   first found nothing. A single-paper question gets a ~3-call budget; when
   several papers need a detailed read the prompt allows ~6 calls and at most
   3 indexed papers. These are *soft* caps: the model is asked to comply.
3. Sets grounding rules: cite with separate `[1][3]` markers (never `[1, 3]`),
   finish with a `References` section numbered consecutively from `[1]`, admit
   when nothing was found, decline non-academic questions, and describe
   methods/results only for papers whose full text was actually retrieved.

There is also a *hard* cap: LangGraph's `recursion_limit` is set to 30 in
`answer_query()`. LangGraph counts model-and-tool steps, so one model → tool
round is roughly two ticks. The cap is deliberately generous — an earlier
value of 8 cut off valid runs that used about three rounds — but it still stops
a runaway loop before it burns unlimited API calls.

**Multi-step retrieval: how the loop actually works.** The agent is not a fixed
chain of steps. LangGraph runs a conversation:

1. The model receives the system prompt, earlier chat turns, and every tool call
   and result produced so far.
2. It either writes the final answer or emits a tool call.
3. LangGraph executes the tool, appends its text output as a new message, and
   calls the model again with the updated history.
4. Repeat until the model stops or the recursion limit is reached.

That is what makes multi-hop questions work: each tool result becomes context
for the next decision. A typical trace for *"Find papers that cite the original
transformer paper and propose improvements to attention mechanisms"* is:

```
turn 1  model -> search_arxiv("original transformer paper")
        tool  -> "Attention Is All You Need", arXiv:1706.03762, abstract, PDF link

turn 2  model -> lookup_citations("1706.03762")
        tool  -> BERT, ViT, GPT-3, CLIP ... titles/authors/years AND arXiv IDs,
                most-cited first

turn 3  model -> index_paper("2010.11929")  [up to 3 such calls when the question
        tool  -> needs details from several papers] "Indexed with N text chunks"

turn 4  model -> search_library("sparse attention reduce quadratic cost")
        tool  -> labelled passages from Methods/Results

turn 5  model -> final answer with [1]...[n] and a References section
```

The exact path varies with the question. A plain "which papers cite X?" stops
after turn 2; the larger budget applies only when the question needs details
from multiple papers.

**Why not index every citing paper?** The question asks for *papers* (plural),
and `lookup_citations` already returns up to 15 of them with arXiv IDs — that is
the answer at the metadata tier. Indexing is a different, much more expensive
operation: it downloads a PDF, embeds every chunk, and costs a model/tool round
per paper. When details from several works are needed, the prompt now allows up
to 3 `index_paper` calls, with the remaining papers cited from metadata only —
and the grounding rules forbid describing methods or results of a paper that
was never opened. It is still a targeted answer, not an exhaustive survey: a
question like "explain how each of these 15 papers improves attention" cannot
be fully served within the budget.

`lookup_citations` includes `ids.arxiv` in its OpenAlex request and prints the
ID in each result, so the agent can pass it straight to `index_paper` without
an extra title search. Two details remain: some citing works were published
only in journals and have no arXiv ID (they stay metadata-only), and OpenAlex
sometimes has duplicate records for one paper. The tool collapses duplicates
by title, preferring the record that has an arXiv ID.

**Two different loops.** The agent tool loop above does retrieval. The judge
and correction path is separate: after the answer is written,
`judge_response()` scores it and `revise_answer()` may rewrite it once using the
*already collected* evidence — no new tools, no re-searching. A low score
therefore triggers a rewrite, not another round of retrieval.

**Judge.** `JUDGE_PROMPT` asks for four integer scores (0–5) — correctness,
faithfulness, relevance, citation accuracy — plus a short critique, as JSON
only. `judge_response()`:

- Creates a `ChatGoogleGenerativeAI` with **`temperature=0`** so the same input
  gets the same score. That replaces the original design of 3 judge calls plus
  a median, saving two API calls per answer.
- Parses the JSON with `_parse_judge_json()`, which tolerates Markdown code
  fences and stray prose around the object, and `_clamp()` forces each score
  into 0–5.
- Keeps the adaptive recheck: if the first average is within
  `JUDGE_RECHECK_MARGIN` (0.5) of `PASS_THRESHOLD` (3.5), it judges once more,
  because that is where a small scoring wobble flips pass to fail. Final scores
  are the median across the one or two judgments.
- Truncates the collected evidence to 24,000 characters to stay inside the
  model's context window.
- Applies a **structural citation guard** after judging. `_has_required_citations()`
  requires a `References` heading and at least one `[n]` marker **in the body
  before that heading**; reference-list numbers like `[1]` do not count. A
  comma-style group such as `[1, 2]` is rejected too, because the prompt asks
  for separate `[1][2]` markers. Gaps in numbering (an answer starting at `[3]`)
  and inline numbers missing from References are rejected as well. On failure
  `citation_accuracy` is capped at 1,
  the critique names the problem, and `JudgeScores.passed` becomes false even
  if the average is high. This closes the gap where the judge scored 5/5 for
  citations that were absent or only present in the reference list.
- Requires **every metric** to reach `MIN_METRIC_SCORE = 3` in addition to the
  3.5 average. Without this, `(2, 5, 2, 5)` averaged 3.5 and passed despite the
  critique saying correctness and relevance were poor.

**Correction.** `revise_answer()` runs when the answer fails any part of the
pass rule (and at most `MAX_CORRECTIONS = 1` time). It gives the model the original question,
the draft, the critique, and the original evidence, and asks for a grounded
rewrite at temperature 0. It deliberately does **not** restart the tool-using
agent: fixing an unsupported claim is cheaper than re-searching. The answer is
then re-judged once.

**Retries.** `_with_retries()` wraps API calls with tenacity: up to 5 attempts,
waiting 2–60 seconds with random jitter. `_should_retry()` allows retries for
connection errors, timeouts, 429, 5xx, and messages like "rate limit" or
"resource exhausted", but not for ordinary client errors such as 400, which
will not fix themselves.

**Data classes.** `JudgeScores` computes `average` and `passed`;
`EvaluatedAnswer` carries everything the UI needs. `collect_context()` gathers
only tool-result messages as the judge's evidence, and `answer_query()` records
a short log of each tool call for the UI's retrieval trace.

### `frontend/app.py` — the chat page

**How to open it:** from the repo root, install dependencies with
`pip install -r final/requirements.txt`, then run
`streamlit run final/frontend/app.py`. Open **http://localhost:8501** in your
browser (Streamlit prints the same URL in the terminal). The app reads
`GOOGLE_API_KEY` from the repo-root `.env` automatically; the first load
downloads the embedding model, so give it a few seconds. Press **Ctrl+C** in
the terminal to stop the server — closing the browser tab does not shut it
down, it keeps listening on port 8501 until interrupted. If the terminal was
closed, find it with `lsof -i :8501` and `kill <PID>`. No separate backend
process needs stopping.

Streamlit reruns the whole script after every button press or chat submission,
so state that must survive lives in `st.session_state`: the chat list and the
agent/library objects.

- `load_dotenv(COURSE_ROOT / ".env")` runs before importing the rest, so the
  API key is found no matter which directory Streamlit was launched from.
- `get_agent()` builds the agent and loads the embedding model once per
  session, not once per question.
- `chat_history()` converts previous turns into `{"role", "content"}` pairs.
  When a question is submitted it is appended to the chat first, so
  `chat_history()[:-1]` passes only the *earlier* turns as memory.
- `on_stage` is a callback passed into `answer_query()`; it updates a
  `st.status` widget with "Searching papers…", "Scoring answer…", etc.
- Each answer shows a score badge, a warning if flagged, an expandable judge
  critique, and an expandable retrieval trace. "Re-evaluate this answer"
  re-runs the judge on the stored answer and stored evidence without redoing
  the research.
- A missing API key or an exhausted recursion budget produces a readable
  message rather than a stack trace.

### Tests

`conftest.py` registers a `live` marker. Offline tests use temporary
directories, fake arXiv clients and fake HTTP sessions to check ID parsing,
chunking, hybrid search, tool wiring, JSON parsing, judge call counts, and the
correction loop. Live tests (deselected with `-m "not live"`) hit arXiv,
OpenAlex, and Gemini. `test_scenarios.py` runs the five questions from the
proposal end-to-end and asserts each judged average is at least 3.5.

---

## 5. Configuration, state, and practical notes

**Configuration** comes from environment variables (loaded from `.env` in the
course folder by `python-dotenv`):

- `GOOGLE_API_KEY` — required for the agent and judge.
- `JUDGE_MODEL` — optional; overrides the judge model so a stronger model can
  grade a cheaper generator.
- `OPENALEX_MAILTO` — optional; an email for OpenAlex's polite pool.

**Generated state** lives in `final/data/` and is gitignored because it can
always be rebuilt:

- `arxiv_cache/` — cached API responses, keyed by a hash of the query.
- `pdfs/` — downloaded PDFs.
- `chroma/` — the persistent vector database.

Deleting that directory starts fresh. The MiniLM embedding model itself is
downloaded by Hugging Face on first use and cached outside the project.

**Trade-offs worth knowing:**

- Judge and rewrite are deterministic, but the generation agent is not —
  asking the same question twice can produce different answers and tool paths.
- The judge grades against the tool results it was given, not against the
  outside world. If a tool returned bad or incomplete evidence, the judge may
  still be satisfied.
- The evidence passed to the judge is capped at 24,000 characters; very long
  retrieval traces are trimmed.
- `recursion_limit=30` is a safety net, not the normal operating budget — the
  prompt asks for about three tool calls. An earlier value of 8 cut off valid
  runs, so it was raised (see the comment above the constant).
- Citation results include arXiv IDs where available, but journal-only citing
  works have none and stay at the metadata level.
- The chat page is single-process: while a question is running, the page waits
  (showing progress) rather than serving other requests.

---

## 6. Where to change what

| I want to change… | Start here |
| --- | --- |
| Which tools exist / what they return | `tools.py` (`build_tools`) |
| Agent behaviour or grounding rules | `agent.py` (`SYSTEM_PROMPT`) |
| Judge metrics, threshold, recheck sensitivity | `agent.py` (`JUDGE_PROMPT`, `JUDGE_RECHECK_MARGIN`, `PASS_THRESHOLD`) |
| Retrieval quality | `vector_store.py` (embeddings, BM25, RRF) and `pdf_extract.py` (chunking) |
| arXiv request rate or caching | `arxiv_api.py` (`ArxivClient`) |
| Citation source / influence ranking | `tools.py` (`lookup_citations`, `find_influential_papers`) |
| Chat presentation | `frontend/app.py` |
