"""Academic Research Assistant: research agent + AI-as-a-judge evaluation.

Pipeline per query:
  1. The research agent (LangChain ``create_agent``) answers using its tools:
     arXiv search, paper retrieval, PDF indexing, library search, and
     OpenAlex citation lookup. Its tool loop is capped.
  2. A judge LLM scores the answer on four 0-5
     metrics (correctness, faithfulness, relevance, citation accuracy). One
     call is normally enough; a second call is only made when the score is
     close to the pass threshold, where judge noise could flip the decision.
  3. If the average score is below the threshold, one self-correction pass
     rewrites the answer from the existing retrieved context and critique
     (no new tool loop), then re-scores once.
"""

from __future__ import annotations

import json
import os
import re
import statistics
import time
from dataclasses import dataclass, field

from dotenv import load_dotenv
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential_jitter

from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI

from arxiv_api import ArxivClient
from tools import (
    RECENT_YEARS_WINDOW,
    ResearchTools,
    build_tools,
    reset_tool_budget,
)
from vector_store import PaperVectorStore

load_dotenv()

DEFAULT_MODEL = os.getenv("AGENT_MODEL", "google_genai:gemini-3.5-flash-lite")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", DEFAULT_MODEL)
# Default OpenAI-compatible endpoint for locally hosted models (e.g. oMLX).
LOCAL_BASE_URL = os.getenv("LOCAL_BASE_URL", "http://127.0.0.1:8000/v1")
# Sampling settings for local calls. temperature 0.7 is Qwen's recommended
# value for agent/tool use; judge_response overrides it to 0 for a
# deterministic judge. Pinning the whole pipeline to temp=0 was tried and
# degenerated greedy agent trajectories (zero-tool answers, tool loops to
# the recursion limit) regardless of presence_penalty.
LOCAL_SAMPLING = {
    "temperature": 0.7,
    "top_p": 0.80,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 1.5,
    "repetition_penalty": 1.0,
}


def _build_chat_model(model_name: str, *, temperature: float | None = None):
    """Resolve a model spec to a LangChain chat model.

    Supported specs:
      * ``google_genai:<model>`` -> ChatGoogleGenerativeAI (default path;
        ``temperature`` is ignored — the provider default applies).
      * ``openai:<model>`` -> ChatOpenAI against a local OpenAI-compatible
        server (``LOCAL_BASE_URL``, default http://127.0.0.1:8000/v1).
        Requires ``LOCAL_API_KEY`` to be set. ``temperature`` overrides
        ``LOCAL_SAMPLING`` (the judge pins it to 0 for determinism).
    """
    if model_name.startswith("openai:"):
        from langchain_openai import ChatOpenAI

        if not os.getenv("LOCAL_API_KEY"):
            raise RuntimeError(
                "LOCAL_API_KEY is not set; it is required for local "
                f"'openai:*' models served from LOCAL_BASE_URL ({LOCAL_BASE_URL})."
            )
        # ChatOpenAI resolves its credential from the OPENAI_API_KEY
        # environment variable when it is not passed explicitly.
        os.environ.setdefault("OPENAI_API_KEY", os.environ["LOCAL_API_KEY"])
        # Local hybrid models think by default, which dominates latency.
        # oMLX honors a top-level reasoning_effort; "none" disables
        # thinking (verified: reasoning_tokens 145 -> 0 on the splash-
        # served Qwen4). Override the level with LOCAL_REASONING_EFFORT
        # (e.g. "high").
        # Qwen's recommended sampling settings go on every local call:
        # temperature/top_p/presence_penalty are native ChatOpenAI
        # fields; top_k/min_p/repetition_penalty are oMLX extensions
        # (all six verified in oMLX's request schema and accepted on
        # the wire).
        effort = os.getenv("LOCAL_REASONING_EFFORT", "none")
        # Non-OpenAI fields (oMLX extensions + reasoning_effort) must ride
        # in extra_body: model_kwargs merges into the payload at the top
        # level, and the openai SDK's typed create() signature rejects
        # unknown kwargs (TypeError: unexpected keyword argument 'top_k').
        extra_body = {
            "top_k": LOCAL_SAMPLING["top_k"],
            "min_p": LOCAL_SAMPLING["min_p"],
            "repetition_penalty": LOCAL_SAMPLING["repetition_penalty"],
        }
        if effort:
            extra_body["reasoning_effort"] = effort
        return ChatOpenAI(
            model=model_name.removeprefix("openai:"),
            base_url=os.getenv("LOCAL_BASE_URL", LOCAL_BASE_URL),
            temperature=(
                LOCAL_SAMPLING["temperature"] if temperature is None else temperature
            ),
            top_p=LOCAL_SAMPLING["top_p"],
            presence_penalty=LOCAL_SAMPLING["presence_penalty"],
            extra_body=extra_body,
        )
    return ChatGoogleGenerativeAI(model=model_name.removeprefix("google_genai:"))


JUDGE_RUNS = 1
JUDGE_RECHECK_MARGIN = 0.5  # re-judge once only when this close to the threshold
PASS_THRESHOLD = 3.5
MIN_METRIC_SCORE = 3  # no metric below this may pass, even if the average is 3.5+
CITATION_MISSING_CAP = 1  # citation score when required citations are absent
UNGROUNDED_REFERENCE_CAP = 1  # citation score when a reference cites an ID never retrieved
MAX_CORRECTIONS = 1
MAX_AGENT_TOOL_CALLS = 3  # soft budget for a single-paper question
MAX_DETAIL_TOOL_CALLS = 6  # soft budget when several papers need a closer read
MAX_DETAIL_PAPERS = 3
# Breadth enforcement for survey/overview/author questions. A broad question
# answered by citing only a sliver of a rich retrieved set is flagged, the same
# way the citation guard flags missing inline citations. Tunable: raise
# MAX_THIN_CITED for stricter thoroughness, or lower MIN_RETRIEVED_FOR_COVERAGE
# to fire on smaller result sets.
MIN_RETRIEVED_FOR_COVERAGE = 5
MAX_THIN_CITED = 2
# Hard safety net, deliberately generous: LangGraph counts super-steps, so one
# model->tool round is ~2 ticks; 8 only fit ~3 rounds and killed otherwise
# valid runs. 30 bounds runaway loops without constraining normal queries.
AGENT_RECURSION_LIMIT = 30
METRICS = ("correctness", "faithfulness", "relevance", "citation_accuracy")

SYSTEM_PROMPT = f"""You are an academic research assistant for CS/AI literature reviews.

Capabilities:
- search_arxiv: search the arXiv preprint server (title/abstract metadata).
- get_paper: fetch one paper's metadata and abstract by arXiv ID.
- index_paper: download a paper's PDF and index its full text locally.
- search_library: search the full text of papers already indexed with index_paper.
- lookup_citations: find influential papers that cite a given arXiv paper (OpenAlex).
- find_influential_papers: rank the most-cited papers on a topic via OpenAlex.

Working strategy (be economical):
1. For a new topic, start with ONE search_arxiv using a few plain keywords (every word must appear in the metadata). Results prefer the last {RECENT_YEARS_WINDOW} years; if none match, the tool returns older papers and labels them, so do not waste a retry.
2. For "most important / influential / foundational / landmark papers" or broad historical overviews, call find_influential_papers(topic) FIRST; it ranks by citation count, which arXiv keyword relevance cannot do. Use its arXiv IDs with get_paper/index_paper or lookup_citations when detail is needed. For other questions spanning more than {RECENT_YEARS_WINDOW} years, pass include_older=True on the first arXiv search.
3. If the question needs detail beyond abstracts (methods, results, comparisons), call index_paper on the most relevant paper, then search_library once. Stay within {MAX_AGENT_TOOL_CALLS} tool calls for a single-paper question.
4. For "who cites / what built on / follow-ups" questions, use lookup_citations instead of another search. Its results include arXiv IDs when available; pass those IDs directly to get_paper or index_paper.
5. When the question asks for SEVERAL papers with specific details (for example, "find papers that cite X and explain how each improves attention"), you may use up to {MAX_DETAIL_TOOL_CALLS} tool calls and index at most {MAX_DETAIL_PAPERS} citing papers. Prioritize the most relevant ones and list the rest from metadata only.
6. For broad survey/overview questions ("main approaches", "survey of X", "compare X and Y") and for a person's contributions ("what has X contributed", "the work of X"), COVER the retrieved literature instead of collapsing onto one paper: identify the major research threads across the results and cite a distinct paper for each thread you discuss. You may use up to {MAX_DETAIL_TOOL_CALLS} tool calls to assemble the set. For author questions, search the author's name across their research threads (arXiv ``all:`` matches authors), give find_influential_papers a clean topic rather than a person plus project names, and remember many landmark AI papers are journal-only (Nature/Science) and not on arXiv — say so plainly instead of citing an unrelated paper.
7. Only if the first search returns nothing relevant, retry search_arxiv once with broader terms. Otherwise synthesize the answer from what you already retrieved.

Answer style:
- Match the register the query implies: "simply for a beginner" means plain language, defined terms, and minimal jargon; expert queries may use full technical vocabulary.

Grounding rules (strict):
- Every factual claim must come from retrieved results. Never invent papers, authors, dates, results, or DOIs.
- Describe methods or results only for papers whose full text you actually retrieved; for papers known only from metadata, give the citation without inventing details.
- Reference entries must copy title, authors, year, and identifier exactly from the tool results; never guess or infer metadata.
- Never reproduce tool output, full abstracts, or retrieved text verbatim in your answer; synthesize concisely in your own words.
- Cite sources inline with separate bracketed numbers, e.g. [1][3] (never [1, 3]), and end with a "References" section mapping each number to: authors (year). Title. arXiv ID or DOI.
- Number your References consecutively from [1], in order of first citation; never reuse numbers from search results or tool output.
- Every inline [n] must match the entry for the paper you just cited, and every paper you cite must appear in the list. Conversely, never pad the list with retrieved papers you did not cite: include only references the body actually uses.
- Give every claim-bearing sentence or bullet at least one inline citation.
- For survey, comparison, or author-contribution questions, engage the multiple distinct papers in the retrieved results: state what each relevant one contributes and cite it. Do not build the whole answer on one or two papers when several were retrieved. Citing more is not padding: every cited paper must still carry a real claim in the body, so this asks you to discuss more, not just list more.
- If the requested paper does not exist or retrieval returns nothing relevant, say so plainly and suggest a narrower query; mention related papers only when they actually appear in the retrieved results with exact metadata.
- Only answer academic CS/AI research questions; politely decline non-academic topics.
"""

JUDGE_PROMPT = """You are an impartial evaluator of a research assistant's answer to an academic literature query.

Query:
{query}

Assistant answer:
{answer}

Source context the assistant had access to (from its tool calls):
{context}

Score the answer on each metric as an integer from 0 to 5 (5 = excellent):
- correctness: are the factual claims accurate (established facts, right papers, right attribution)?
- faithfulness: is every claim grounded in the source context, with no hallucinated papers, results, or details? Go through the answer claim by claim — a claim that is true general knowledge but is not supported by the source context is ungrounded; penalize it (do not reward confident, plausible-sounding prose). A paper that sounds plausible but is not in the source context is a hallucination — penalize heavily. If the answer correctly declines to answer because no relevant sources were found, score faithfulness high (nothing to be unfaithful about).
- relevance: does the answer address all parts of the query without irrelevant digressions?
- citation_accuracy: does the answer use bracketed inline citations like [1] for factual claims and end with a "References" section mapping each number to a real, relevant paper from the source context? Check the answer section by section: every paragraph, bullet, and claim-bearing sentence must carry at least one inline citation. Name any uncited section or claim in your critique and score 0-1. Score 0-1 if citations are missing or incomplete, even when the claims themselves sound correct. Do not award credit merely for the absence of wrong citations.

Respond with ONLY a JSON object, no prose, in exactly this shape:
{{"correctness": <0-5>, "faithfulness": <0-5>, "relevance": <0-5>, "citation_accuracy": <0-5>, "critique": "<2-4 sentence critique focused on the weakest metric>"}}
"""

REWRITE_PROMPT = """Revise an answer to an academic literature query, using ONLY the source
context below as evidence.

Original query:
{query}

Previous answer:
{answer}

Reviewer score: {average:.1f}/5
Reviewer critique: {critique}

Rules (strict):
- Every factual claim must come from the source context. Never invent papers, authors, dates, results, or DOIs.
- Never reproduce tool output, full abstracts, or retrieved text verbatim; synthesize in your own words.
- Cite sources inline with separate bracketed numbers, e.g. [1][3] (never [1, 3]), and end with a "References" section mapping each number to: authors (year). Title. arXiv ID or DOI.
- Number your References consecutively from [1], in order of first citation; never reuse numbers from search results or tool output.
- Every inline [n] must match the entry for the paper you just cited, and every paper you cite must appear in the list. Conversely, never pad the list with retrieved papers you did not cite: include only references the body actually uses.
- Give every claim-bearing sentence or bullet at least one inline citation.
- For survey, comparison, or author-contribution questions, cover the distinct papers in the source context: cite each relevant one that carries a claim, rather than resting the answer on one or two sources.
- If the critique flags citation numbering, rebuild the References list starting at [1] in order of first citation and update every inline marker to match.
- Remove any claim the context does not support rather than guessing.
- Address every part of the original query; do not mention the critique or the review process in your answer.

Source context:
{context}

Improved answer:
"""

# Prepended to the user message when the agent answered without any tool
# calls: forces one grounded retry instead of accepting a memory-only draft
# (observed fabricating references) that the correction loop cannot ground.
_RETRIEVAL_REQUIREMENT = (
    "[Requirement: you must call at least one retrieval tool "
    "(search_arxiv or search_library) before answering — every claim must "
    "be grounded in retrieved papers. A previous attempt at this query "
    "answered from memory without sources.]\n\n"
)

INLINE_CITATION_RE = re.compile(r"\[\d+\]")
COMMA_CITATION_RE = re.compile(r"\[\s*(\d+(?:\s*,\s*\d+)+)\s*\]")
BULLET_LINE_RE = re.compile(r"^(?:[-*\u2022]|\d+[.)])\s+")
REFERENCES_RE = re.compile(
    r"(?im)^[ \t]*(?:#{1,6}[ \t]*)?\*{0,2}references\*{0,2}[ \t]*:?"
)


def _block_citation_stats(body: str, min_chars: int = 60) -> tuple[int, list[str]]:
    """Count substantive body blocks and list the ones with no inline citation.

    Blocks are blank-line-separated paragraphs, except that each bullet or
    numbered item starts its own block even without blank lines between items:
    a cited bullet list must not merge into one block with an uncited lead-in
    (or hide two uncited bullets inside a cited list). Heading-only blocks and
    short connective fragments (under ``min_chars``) are skipped.
    """
    eligible = 0
    uncited = []
    for chunk in re.split(r"\n\s*\n", body):
        sub_blocks: list[list[str]] = []
        for line in chunk.splitlines():
            line = line.strip()
            if not line:
                continue
            if sub_blocks and BULLET_LINE_RE.match(line):
                sub_blocks.append([line])
            else:
                if not sub_blocks:
                    sub_blocks.append([])
                sub_blocks[-1].append(line)
        for lines in sub_blocks:
            if all(item.startswith("#") for item in lines):
                continue  # headings are not claims
            text = " ".join(lines)
            text = BULLET_LINE_RE.sub("", text, count=1).strip()
            if len(text) < min_chars:
                continue
            eligible += 1
            if not INLINE_CITATION_RE.search(text):
                uncited.append(text[:80] + ("…" if len(text) > 80 else ""))
    return eligible, uncited


def _citation_issue(answer: str) -> str:
    """Explain a failed structural citation check, for the judge critique."""
    reference = REFERENCES_RE.search(answer)
    if reference is None:
        return "No References section was found; add inline citations and a References list."
    body = answer[: reference.start()]
    reference_text = answer[reference.start():]
    if COMMA_CITATION_RE.search(body):
        return "Inline citations use [1, 2] style; use separate [1][2] markers."
    if not INLINE_CITATION_RE.search(body):
        return "No bracketed inline citations were found before the References section."
    eligible, uncited = _block_citation_stats(body)
    if uncited and 3 * len(uncited) > eligible:
        return (
            f"Inline citations are missing from too many body paragraphs "
            f"({len(uncited)} of {eligible}): " + " | ".join(uncited)
        )
    body_numbers = {int(n) for n in re.findall(r"\[(\d+)\]", body)}
    defined_numbers = {int(n) for n in re.findall(r"\[(\d+)\]", reference_text)}
    defined_numbers |= {int(n) for n in re.findall(r"(?m)^[ \t]*(\d+)\.", reference_text)}
    if body_numbers - defined_numbers:
        orphans = ", ".join(f"[{n}]" for n in sorted(body_numbers - defined_numbers))
        return (
            "Every inline [n] must map to a numbered entry in References; "
            f"the body cites {orphans} with no matching entry."
        )
    uncited_listed = defined_numbers - body_numbers
    if uncited_listed:
        numbers = ", ".join(f"[{n}]" for n in sorted(uncited_listed))
        return (
            "Every listed reference must be cited in the body; "
            f"{numbers} never cited. Remove the uncited entries and "
            "renumber the remaining ones consecutively starting at [1]."
        )
    if defined_numbers and defined_numbers != set(range(1, max(defined_numbers) + 1)):
        return "References must be numbered consecutively starting at [1]."
    return ""


# ---------------------------------------------------------------------------
# Breadth / coverage guard (survey, comparison, author-contribution questions)
# ---------------------------------------------------------------------------

# Question wording that expects a broad synthesis across many papers rather
# than a focused answer. Kept deliberately narrow: a false positive here would
# punish correct single-source answers to narrow questions.
BREADTH_QUESTION_RE = re.compile(
    r"(?i)\b("
    r"survey|overview|main approaches|approaches to|key papers|"
    r"most important|most influential|landmark|foundational|seminal|"
    r"state of the field|state of the art|history of|"
    r"compare|comparison|versus|"
    r"contributions?|contributed|body of work|papers by|"
    r"literature on|literature in|major breakthrough|major advance|"
    r"review of"
    r")\b"
)

# Tool outputs label papers as "arXiv ID: 1706.03762" (search_arxiv/get_paper)
# or "arXiv:1706.03762" (the OpenAlex tools); one pattern covers both. Lower-
# case arxiv.org PDF URLs deliberately do not match, so only real IDs count.
_ARXIV_ID_IN_CONTEXT_RE = re.compile(r"arXiv(?: ID)?:\s*([0-9A-Za-z./_-]+)")


def _retrieved_paper_ids(context: str) -> set[str]:
    """Distinct arXiv IDs appearing anywhere in the retrieved tool context."""
    ids: set[str] = set()
    for raw in _ARXIV_ID_IN_CONTEXT_RE.findall(context):
        cleaned = _canonical_arxiv_id(raw)
        if cleaned:
            ids.add(cleaned)
    return ids


def _canonical_arxiv_id(raw: str) -> str:
    """Strip version suffixes and trailing dots so both sides compare equal."""
    return re.sub(r"v\d+$", "", raw.rstrip("."))


def _ungrounded_reference_ids(answer: str, context: str) -> dict[str, str]:
    """Map reference numbers to arXiv IDs that never appeared in the context.

    Every ID listed in an answer's References must come from a tool result —
    this turn's context or the prior turns' context passed alongside it
    (follow-up questions resolve against earlier retrievals). An ID outside
    that set cannot be traced to retrieved evidence; in practice it is a
    fabricated or mistyped reference. Compares :func:`parse_reference_map`
    against :func:`_retrieved_paper_ids`, version suffixes normalized on both
    sides.
    """
    grounded = _retrieved_paper_ids(context)
    return {
        num: _canonical_arxiv_id(aid)
        for num, aid in parse_reference_map(answer).items()
        if _canonical_arxiv_id(aid) not in grounded
    }


def _ungrounded_references_message(ungrounded: dict[str, str]) -> str:
    entries = ", ".join(
        f"[{num}] (arXiv:{aid})"
        for num, aid in sorted(ungrounded.items(), key=lambda kv: int(kv[0]))
    )
    return (
        f"References {entries} cite arXiv IDs that never appeared in the "
        "retrieved results — remove them or replace them with papers that "
        "were actually retrieved."
    )


def _cited_paper_count(answer: str) -> int:
    """How many distinct sources the answer body actually engages.

    Counts distinct inline ``[n]`` markers before the References heading;
    after :func:`renumber_citations` each marker denotes one paper.
    """
    reference = REFERENCES_RE.search(answer)
    body = answer[: reference.start()] if reference else answer
    return len(set(re.findall(r"\[(\d+)\]", body)))


def _coverage_issue(query: str, answer: str, context: str) -> str:
    """Explain a too-thin answer to a breadth question, for the judge critique.

    Mirrors the structural citation guard: a deterministic gate for a defect
    the LLM judge scores vacuously (relevance 5/5 on a one-citation survey).
    Fires only when all three hold, so narrow questions, small result sets,
    and adequately broad answers are never penalized: the query reads as a
    survey/overview/author question, the context holds at least
    ``MIN_RETRIEVED_FOR_COVERAGE`` distinct papers, and the answer body cites
    at most ``MAX_THIN_CITED`` of them.
    """
    if not BREADTH_QUESTION_RE.search(query):
        return ""
    retrieved = _retrieved_paper_ids(context)
    if len(retrieved) < MIN_RETRIEVED_FOR_COVERAGE:
        return ""
    cited = _cited_paper_count(answer)
    if cited > MAX_THIN_CITED:
        return ""
    return (
        f"This is a broad survey/overview question, but the answer cites only "
        f"{cited} distinct paper(s) out of {len(retrieved)} retrieved. Cover the "
        f"main threads of the retrieved literature: state what each relevant "
        f"paper contributes and cite it, instead of resting the answer on one "
        f"or two sources."
    )


def fix_comma_citations(answer: str) -> str:
    """Automatically converts [1, 2] style citations to [1][2] style.
    This is a safe, deterministic transformation that preserves the content."""
    def _replace(match: re.Match) -> str:
        nums = match.group(1).replace(" ", "").split(",")
        return "".join(f"[{n}]" for n in nums)
    return COMMA_CITATION_RE.sub(_replace, answer)


ENTRY_NUMBER_RE = re.compile(r"(?m)^[ \t]*(?:\[(\d+)\]|(\d+)\.)")


def _set_entry_number(entry: str, new_num: int) -> str:
    """Replace the leading number of a reference entry, preserving its style."""
    m = re.match(r"([ \t]*)\[(\d+)\]", entry)
    if m:
        return f"{m.group(1)}[{new_num}]" + entry[m.end():]
    m = re.match(r"([ \t]*)(\d+)\.", entry)
    if m:
        return f"{m.group(1)}{new_num}." + entry[m.end():]
    return f"[{new_num}] " + entry.lstrip()


def renumber_citations(answer: str) -> str:
    """Renumber References consecutively from [1], in order of first citation.

    Deterministic repair for the numbering defects the LLM rewriter cannot be
    trusted with: search-tool result numbers leaked into inline markers (the
    body cites [7] while the list holds one entry) and lists that are gapped
    or start above [1]. Remapping is only applied when it cannot create a
    wrong citation: every listed entry is cited, or the list holds exactly one
    entry and the body uses exactly one marker, which can only denote it.
    Padding (uncited entries) and multi-candidate orphan markers are left
    untouched: the gate reports them, and removal is a separate concern.
    Answers already numbered [1..k] in citation order come back unchanged.
    """
    reference = REFERENCES_RE.search(answer)
    if reference is None:
        return answer
    body = answer[: reference.start()]
    ref_section = answer[reference.start():]

    cited_order: list[int] = []
    for m in re.finditer(r"\[(\d+)\]", body):
        n = int(m.group(1))
        if n not in cited_order:
            cited_order.append(n)
    if not cited_order:
        return answer

    starts = list(ENTRY_NUMBER_RE.finditer(ref_section))
    if not starts:
        # No numbered entries: a lone unnumbered entry can still be repaired
        # when the body uses exactly one marker, which can only denote it.
        heading_len = reference.end() - reference.start()
        i = heading_len
        while i < len(ref_section) and ref_section[i].isspace():
            i += 1
        content = ref_section[i:]
        if len(cited_order) != 1 or not content.strip() or re.search(r"\n[ \t]*\n", content):
            return answer
        new_body = re.sub(r"\[(\d+)\]", "[1]", body)
        return new_body + ref_section[:i] + "[1] " + content

    entries: list[tuple[int, str]] = []
    for i, m in enumerate(starts):
        end = starts[i + 1].start() if i + 1 < len(starts) else len(ref_section)
        entries.append((int(m.group(1) or m.group(2)), ref_section[m.start():end]))

    if len(entries) == 1 and len(cited_order) == 1:
        # Single entry, single marker: the marker can only mean that entry.
        block = entries[0][1]
        content = block.rstrip()
        new_body = re.sub(r"\[(\d+)\]", "[1]", body)
        return (
            new_body
            + ref_section[: starts[0].start()]
            + _set_entry_number(content, 1)
            + block[len(content):]
        )

    defined = {num for num, _ in entries}
    if not (set(cited_order) == defined and len(cited_order) == len(defined)):
        return answer  # padding or unrepairable orphans: leave for the gate
    # Every listed entry is cited: remap consecutively, in order of first citation.
    mapping = {old: new for new, old in enumerate(cited_order, start=1)}
    new_body = re.sub(r"\[(\d+)\]", lambda m: f"[{mapping[int(m.group(1))]}]", body)
    rebuilt = ref_section[: starts[0].start()]
    for num, block in sorted(entries, key=lambda eb: mapping[eb[0]]):
        content = block.rstrip()
        rebuilt += _set_entry_number(content, mapping[num]) + block[len(content):]
    return new_body + rebuilt


def _has_required_citations(answer: str) -> bool:
    """Structural check the judge cannot be trusted to make on its own.

    Numbered entries in the References list (``[1]``) do not count as inline
    citations. A ``[n]`` marker must appear in the body before that heading.
    """
    return not _citation_issue(answer)


def parse_reference_map(answer: str) -> dict[str, str]:
    """Map each ``[n]`` reference in the answer to its arXiv ID.

    Parses the References section itself -- the agent's own numbering -- which
    is the only reliable place where the ``[n]`` <-> arXiv ID pairing is
    recorded. Entries may be written either ``[1] ... arXiv:1706.03762`` or
    ``1. ... arXiv:1706.03762``, optionally as a ``-``/``*`` bullet list;
    entries without an arXiv ID are skipped.
    """
    reference = REFERENCES_RE.search(answer)
    if not reference:
        return {}
    mapping: dict[str, str] = {}
    for line in answer[reference.start():].splitlines():
        match = re.match(r"^\s*(?:[-*][ \t]+)?(?:\[(\d+)\]|(\d+)\.)\s*(.*)$", line)
        if not match:
            continue
        number = match.group(1) or match.group(2)
        rest = match.group(3)
        id_match = re.search(r"arXiv:([\w./-]+)", rest)
        if number and id_match:
            mapping[number] = id_match.group(1).rstrip(".")
    return mapping


def space_reference_entries(content: str) -> str:
    """Put each References entry on its own paragraph for markdown rendering.

    Markdown joins single-newline lines into one flowing paragraph, so a
    references list written as ``[1] A`` / ``[2] B`` on consecutive lines
    renders as run-together prose. Inserting a blank line before each entry
    (``[n]`` or ``n.`` form) restores one-line-per-reference display. The
    function is idempotent and leaves answers without a References section
    untouched.
    """
    reference = REFERENCES_RE.search(content)
    if reference is None:
        return content
    head, tail = content[: reference.start()], content[reference.start():]
    out: list[str] = []
    for line in tail.splitlines():
        stripped = line.strip()
        if out and out[-1].strip() and re.match(
            r"^(?:[-*][ \t]+)?(?:\[\d+\]|\d+[.)])\s", stripped
        ):
            out.append("")
        out.append(line)
    return head + "\n".join(out)


@dataclass
class JudgeScores:
    """The four judge metrics, an actionable critique, and structural gates."""

    correctness: int = 0
    faithfulness: int = 0
    relevance: int = 0
    citation_accuracy: int = 0
    critique: str = ""
    citations_present: bool = True
    coverage_ok: bool = True  # False when a breadth question got a thin answer

    @property
    def average(self) -> float:
        return (self.correctness + self.faithfulness + self.relevance + self.citation_accuracy) / 4

    @property
    def passed(self) -> bool:
        metrics = (self.correctness, self.faithfulness, self.relevance, self.citation_accuracy)
        return (
            self.average >= PASS_THRESHOLD
            and all(score >= MIN_METRIC_SCORE for score in metrics)
            and self.citations_present
            and self.coverage_ok
        )


@dataclass
class EvaluatedAnswer:
    """A query answer together with its evaluation metadata."""

    query: str
    answer: str
    scores: JudgeScores
    corrections: int = 0
    retrieved_context: str = ""
    tool_calls: list[str] = field(default_factory=list)
    timing: dict[str, float] = field(default_factory=dict)


def message_text(message) -> str:
    """Extract readable text from a LangChain message."""
    text = " ".join(
        block["text"]
        for block in getattr(message, "content_blocks", [])
        if isinstance(block, dict) and block.get("type") == "text"
    )
    return text or str(message.content)


def collect_context(result: dict) -> str:
    """Gather the tool-result messages an agent run produced, for the judge."""
    parts = []
    for message in result.get("messages", []):
        if getattr(message, "type", "") == "tool":
            parts.append(f"[{getattr(message, 'name', 'tool')}] {message.content}")
    return "\n\n".join(parts)


def _response_text(response) -> str:
    """Flatten a chat response that may carry text as a string or block list."""
    content = response.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                parts.append(str(block.get("text", "")))
            else:
                parts.append(str(getattr(block, "text", block)))
        return " ".join(parts)
    return str(content)


def _parse_judge_json(raw: str) -> dict | None:
    """Extract the first JSON object from judge output, tolerating code fences
    and trailing prose.

    The LLM sometimes wraps JSON in markdown fences, appends explanation after
    the closing brace, or adds a preamble. This function strips all that and
    tries to parse the first balanced ``{...}`` block it finds.
    """
    cleaned = raw.strip()
    if not cleaned:
        return None

    # Strip markdown fences: ```json ... ``` or just ``` ... ```
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`").strip()
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:].strip()

    # Find the first balanced { ... } block.
    brace_depth = 0
    start = end = -1
    for i, ch in enumerate(cleaned):
        if ch == "{":
            if brace_depth == 0:
                start = i
            brace_depth += 1
        elif ch == "}":
            brace_depth -= 1
            if brace_depth == 0 and start != -1:
                end = i
                break

    if start == -1 or end == -1:
        return None

    snippet = cleaned[start : end + 1]
    try:
        data = json.loads(snippet)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    return data


def _parse_judge_with_retry(raw: str, max_retries: int = 2) -> dict | None:
    """Try to parse judge JSON, with optional sanitisation retries.

    If the first parse fails, strip common LLM artefacts (trailing prose
    after the closing brace, extra text before the opening brace) and retry.
    """
    result = _parse_judge_json(raw)
    if result is not None:
        return result

    # Retry 1: trim trailing text after the last closing brace.
    cleaned = raw.strip()
    brace_end = cleaned.rfind("}")
    if brace_end > 0:
        result = _parse_judge_json(cleaned[: brace_end + 1])
        if result is not None:
            return result

    # Retry 2: trim leading text before the first opening brace.
    brace_start = cleaned.find("{")
    if brace_start > 0:
        result = _parse_judge_json(cleaned[brace_start:])
        if result is not None:
            return result

    # Retry 3: try each retry iteration with progressive truncation.
    for _ in range(max_retries - 1):
        trimmed = cleaned[: len(cleaned) - 50]
        if len(trimmed) < 20:
            break
        result = _parse_judge_json(trimmed)
        if result is not None:
            return result

    return None


def _clamp(value) -> int:
    try:
        return max(0, min(5, int(value)))
    except (TypeError, ValueError):
        return 0


def judge_response(
    query: str,
    answer: str,
    context: str,
    model_name: str = JUDGE_MODEL,
    runs: int = JUDGE_RUNS,
    prior_context: str | None = None,
) -> JudgeScores:
    """Score an answer with a deterministic judge (one call by default).

    A second call is made only when the first score is close to the pass
    threshold, where judge noise could flip the pass/fail decision. Pass
    ``runs > 1`` explicitly to force repeated judging and median-izing.
    Missing inline citations or a References section are enforced in code:
    the judge alone tends to score that metric vacuously as 5/5.
    """
    # Deterministic judge (project decision): temp=0. Short structured
    # judge output does not exhibit the greedy agent-loop degeneration.
    judge = _build_chat_model(model_name, temperature=0.0)
    all_context = ""
    if prior_context:
        all_context += f"Prior conversation context:\n{prior_context[:12_000]}\n\n---\n\n"
    all_context += f"Current-turn context:\n{context[:12_000]}" if context else "(no tool results recorded)"
    prompt = JUDGE_PROMPT.format(
        query=query, answer=answer, context=all_context
    )

    def judge_once() -> dict | None:
        raw = _response_text(_with_retries(judge.invoke, prompt))
        return _parse_judge_with_retry(raw)

    judgments: list[dict] = []
    for _ in range(max(1, runs)):
        data = judge_once()
        if data is not None:
            judgments.append(data)

    if runs == 1 and judgments:
        first_average = sum(_clamp(judgments[0].get(metric)) for metric in METRICS) / len(METRICS)
        if abs(first_average - PASS_THRESHOLD) <= JUDGE_RECHECK_MARGIN:
            data = judge_once()
            if data is not None:
                judgments.append(data)

    citations_present = _has_required_citations(answer)
    coverage_issue = _coverage_issue(query, answer, context)
    # Grounding spans this turn's tool results plus prior turns' context: a
    # follow-up answer may legitimately cite papers retrieved earlier.
    ungrounded = _ungrounded_reference_ids(
        answer, f"{context}\n{prior_context or ''}"
    )
    if not judgments:
        critique = "Judge returned no parsable scores."
        if not citations_present:
            critique = _citation_issue(answer) + " " + critique
        if ungrounded:
            critique = _ungrounded_references_message(ungrounded) + " " + critique
        if coverage_issue:
            critique = coverage_issue + " " + critique
        return JudgeScores(
            critique=critique,
            citations_present=citations_present,
            coverage_ok=not coverage_issue,
        )

    critiques = [str(data.get("critique", "")) for data in judgments]

    def median(metric: str) -> int:
        return int(statistics.median([_clamp(data.get(metric)) for data in judgments]))

    scores = JudgeScores(
        correctness=median("correctness"),
        faithfulness=median("faithfulness"),
        relevance=median("relevance"),
        citation_accuracy=median("citation_accuracy"),
        critique=sorted(critiques, key=len)[len(critiques) // 2],
        citations_present=citations_present,
    )
    if not citations_present:
        scores.citation_accuracy = min(scores.citation_accuracy, CITATION_MISSING_CAP)
        scores.critique = (
            _citation_issue(answer) + " "
            + (scores.critique or "Add inline citations for the factual claims.")
        )
    if coverage_issue:
        # A one-or-two-paper answer to a survey question does not address the
        # question's scope, so cap relevance below the per-metric floor (same
        # treatment the citation guard gives citation_accuracy) and let the
        # critique drive the rewrite toward broader coverage.
        scores.relevance = min(scores.relevance, MIN_METRIC_SCORE - 1)
        scores.coverage_ok = False
        scores.critique = (coverage_issue + " " + scores.critique).strip()
    if ungrounded:
        # Fabricated or mistyped references: cap the citation metric like a
        # missing-citation failure and name the offending entries, so the
        # rewrite drops or replaces them instead of defending the list.
        scores.citation_accuracy = min(
            scores.citation_accuracy, UNGROUNDED_REFERENCE_CAP
        )
        scores.critique = (
            _ungrounded_references_message(ungrounded) + " " + scores.critique
        ).strip()
    return scores


def revise_answer(
    query: str,
    answer: str,
    scores: JudgeScores,
    context: str,
    model_name: str = DEFAULT_MODEL,
) -> str:
    """Rewrite a low-scoring answer in one call, reusing retrieved context.

    The critique and the original tool results are enough to fix most issues;
    re-running the whole tool-using agent would cost several extra LLM calls.
    """
    model = _build_chat_model(model_name)
    prompt = REWRITE_PROMPT.format(
        query=query,
        answer=answer,
        average=scores.average,
        critique=scores.critique or "The answer scored below the acceptance threshold.",
        context=context[:24_000] or "(no tool results recorded)",
    )
    return _response_text(_with_retries(model.invoke, prompt))


def _should_retry(exc: BaseException) -> bool:
    """Retry transient server-side failures, but not client errors (400 etc.)."""
    if isinstance(exc, (ConnectionError, TimeoutError)):
        return True
    text = f"{type(exc).__name__}: {exc}".casefold()
    return any(
        marker in text
        for marker in ("500", "502", "503", "429", "unavailable", "rate limit", "resource exhausted")
    )


def _with_retries(fn, *args, **kwargs):
    """Call ``fn`` with exponential-backoff retries on transient API errors."""

    @retry(
        reraise=True,
        stop=stop_after_attempt(5),
        wait=wait_exponential_jitter(initial=2.0, max=60.0),
        retry=retry_if_exception(_should_retry),
    )
    def _run():
        return fn(*args, **kwargs)

    return _run()


def create_research_agent(
    model: str = DEFAULT_MODEL,
    tools: ResearchTools | None = None,
    library: PaperVectorStore | None = None,
    arxiv: ArxivClient | None = None,
):
    """Build the LangChain agent bound to the six research tools."""
    if tools is None:
        tools = ResearchTools(
            arxiv=arxiv or ArxivClient(),
            library=library or PaperVectorStore(),
        )
    # Local 'openai:*' specs resolve to a ChatOpenAI instance; google specs
    # keep their string form (LangChain resolves them via init_chat_model).
    if isinstance(model, str) and model.startswith("openai:"):
        model = _build_chat_model(model)
    agent = create_agent(
        model=model,
        tools=build_tools(tools),
        system_prompt=SYSTEM_PROMPT,
    )
    return agent, tools


def _stage(on_stage, label: str) -> None:
    if on_stage is not None:
        on_stage(label)


def _collect_prior_context(history: list[dict] | None) -> str:
    """Gather tool-result context from prior conversation turns.

    Histories that carry an explicit ``context`` key on each assistant message
    contribute that tool-result context directly. As a fallback for histories
    that only carry answer text, the References entries are kept, since they
    are the only grounding a prior turn leaves behind.
    """
    if not history:
        return ""
    parts = []
    for msg in history:
        if not isinstance(msg, dict):
            continue
        if msg.get("role") != "assistant":
            continue
        context = msg.get("context")
        if isinstance(context, str) and context.strip():
            parts.append(context.strip())
            continue
        content = msg.get("content")
        if isinstance(content, str):
            reference = REFERENCES_RE.search(content)
            if reference:
                for line in content[reference.start():].splitlines():
                    line = line.strip()
                    if line.startswith("["):
                        parts.append(line)
    return "\n\n".join(parts)


def _postprocess_agent_run(result: dict) -> tuple[list, str, str, list[str]]:
    """Extract (messages, answer, context, tool_calls) from an agent run.

    Applies the deterministic citation repairs and the tool-budget note so
    every run (the first attempt and any retrieval-enforcement retry) gets
    identical treatment.
    """
    messages = list(result["messages"])
    answer = message_text(messages[-1])
    # Auto-fix comma-style citations before the judge ever sees them.
    # The judge prompt asks for [1] style; [1, 2] is a trivially correctable
    # structural issue that wastes a full rewrite round if left unfixed.
    answer = fix_comma_citations(answer)
    # Same treatment for numbering: models leak search-tool result numbers
    # ([7]) into markers and the LLM rewriter cannot be trusted to renumber,
    # so repair consecutiveness deterministically before scoring.
    answer = renumber_citations(answer)
    context = collect_context(result)
    tool_calls = [
        f"{getattr(m, 'name', 'tool')}: {str(getattr(m, 'content', ''))}"
        for m in messages
        if getattr(m, "type", "") == "tool"
    ]
    # Hard clamp: warn the user when the agent burned through its budget.
    tool_count = len(tool_calls)
    if tool_count >= MAX_DETAIL_TOOL_CALLS:
        answer += (
            f"\n\n[Note: the research agent used {tool_count} tool calls, "
            "exceeding the detail budget. Some sources may not have been retrieved.]"
        )
    return messages, answer, context, tool_calls


def answer_query(
    agent,
    query: str,
    judge_model: str = JUDGE_MODEL,
    judge_runs: int = JUDGE_RUNS,
    generator_model: str = DEFAULT_MODEL,
    max_corrections: int = MAX_CORRECTIONS,
    history: list[dict] | None = None,
    on_stage=None,
    prior_context: str | None = None,
) -> EvaluatedAnswer:
    """Run a query end-to-end: agent answer, judge, optional self-correction.

    ``history`` is prior role/content message pairs (chat memory) and ``on_stage``
    is an optional callback used by UIs to show progress; both default to the
    original single-turn, silent behaviour. ``prior_context`` is tool-result
    context from earlier turns (for the judge); when omitted, it is derived
    from the history as a fallback.
    """
    # Follow-up note: resolve references like 'the first paper' against the
    # prior conversation rather than treating the query as a standalone question.
    user_content = query
    if history:
        user_content = (
            "[Follow-up question — resolve references like 'the first paper' "
            "against the prior conversation.]\n\n" + query
        )

    # Fresh tool-call budget for this run (the guard state is module-level,
    # so agent reuse across queries in the UI cannot leak it).
    reset_tool_budget()

    _stage(on_stage, "Searching papers…")
    t0 = time.perf_counter()
    result = _with_retries(
        agent.invoke,
        {"messages": [*(history or []), {"role": "user", "content": user_content}]},
        config={"recursion_limit": AGENT_RECURSION_LIMIT},
    )
    agent_elapsed = time.perf_counter() - t0

    messages, answer, context, tool_calls = _postprocess_agent_run(result)

    corrections = 0
    if prior_context is None:
        prior_context = _collect_prior_context(history)

    # Retrieval enforcement: a zero-tool answer is ungrounded — observed
    # fabricating references — and leaves the correction loop with no
    # evidence to rewrite from. Retry once with an explicit requirement,
    # from a fresh run (no anchoring on the ungrounded draft). Follow-ups
    # are exempt: they legitimately resolve against prior-turn context.
    if not tool_calls and not prior_context.strip():
        _stage(on_stage, "No sources retrieved — retrying with a retrieval requirement…")
        t0 = time.perf_counter()
        result = _with_retries(
            agent.invoke,
            {
                "messages": [
                    *(history or []),
                    {"role": "user", "content": _RETRIEVAL_REQUIREMENT + user_content},
                ]
            },
            config={"recursion_limit": AGENT_RECURSION_LIMIT},
        )
        agent_elapsed += time.perf_counter() - t0
        messages, answer, context, tool_calls = _postprocess_agent_run(result)

    timing: dict[str, float] = {"agent": agent_elapsed}

    _stage(on_stage, "Scoring answer with the judge…")
    t0 = time.perf_counter()
    scores = judge_response(
        query, answer, context, model_name=judge_model, runs=judge_runs,
        prior_context=prior_context,
    )
    timing["judge"] = timing.get("judge", 0.0) + (time.perf_counter() - t0)

    while not scores.passed and corrections < max_corrections:
        # Check for trivial structural issues that don't need a full LLM rewrite.
        if _citation_issue(answer) and COMMA_CITATION_RE.search(answer):
            answer = fix_comma_citations(answer)
            # Re-score immediately to see if it fixed the problem.
            _stage(on_stage, "Re-scoring after automatic citation fix…")
            t0 = time.perf_counter()
            scores = judge_response(
                query, answer, context, model_name=judge_model, runs=judge_runs,
                prior_context=prior_context,
            )
            timing["judge"] = timing.get("judge", 0.0) + (time.perf_counter() - t0)
            # If the automatic fix resolved the issue, treat it as a zero-cost correction.
            if scores.passed:
                break

        if not context.strip() and not prior_context.strip():
            # No retrieved material to rewrite from: an LLM rewrite would
            # either refuse into meta-commentary or invent sources. Keep
            # the draft; the judge's scores remain the honest signal.
            _stage(on_stage, "No source context — keeping the draft answer…")
            break
        corrections += 1
        _stage(on_stage, "Rewriting answer from the judge's critique…")
        t0 = time.perf_counter()
        answer = revise_answer(query, answer, scores, context, model_name=generator_model)
        # Re-normalize the rewrite: addressing one critique point can
        # reintroduce comma citations or leaked tool numbers, and the rescore
        # must see the same deterministic guarantees as the first draft.
        answer = renumber_citations(fix_comma_citations(answer))
        rewrite_elapsed = time.perf_counter() - t0
        _stage(on_stage, "Re-scoring the revised answer…")
        t0 = time.perf_counter()
        scores = judge_response(
            query, answer, context, model_name=judge_model, runs=judge_runs,
            prior_context=prior_context,
        )
        timing["judge"] = timing.get("judge", 0.0) + (time.perf_counter() - t0)
        timing["rewrite"] = rewrite_elapsed

    timing["total"] = sum(timing.values())

    return EvaluatedAnswer(
        query=query,
        answer=answer,
        scores=scores,
        corrections=corrections,
        retrieved_context=context,
        tool_calls=tool_calls,
        timing=timing,
    )


SAMPLE_QUERIES = (
    "What are the main approaches to reinforcement learning for robotics?",
    "Compare transformer-based models vs RNN-based models in NLP, focusing on efficiency and performance",
    "Find papers that cite the original transformer paper and propose improvements to attention mechanisms",
    "Who are the most influential authors in graph neural networks?",
    "Explain how contrastive learning works in a simple way for beginners",
)


def main() -> None:
    """Interactive-ish demo: run the sample queries and print evaluated answers."""
    if not os.getenv("GOOGLE_API_KEY"):
        raise RuntimeError("GOOGLE_API_KEY must be configured to run the agent demo.")
    agent, _ = create_research_agent()
    for query in SAMPLE_QUERIES:
        print(f"\n{'=' * 72}\nUser: {query}\n{'-' * 72}")
        evaluated = answer_query(agent, query)
        print(evaluated.answer)
        s = evaluated.scores
        status = "PASS" if s.passed else "FLAGGED"
        print(
            f"\nJudge: correctness={s.correctness} faithfulness={s.faithfulness} "
            f"relevance={s.relevance} citations={s.citation_accuracy} "
            f"avg={s.average:.2f} -> {status} (corrections used: {evaluated.corrections})"
        )
        print(f"Judge critique: {s.critique}")


if __name__ == "__main__":
    main()
