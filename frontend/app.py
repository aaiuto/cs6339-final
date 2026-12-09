"""Streamlit chat front end for the Academic Research Assistant.

Run from the repo root:

    streamlit run frontend/app.py

Each question is answered by the full backend pipeline (tool-using agent,
judge scoring, optional self-correction). Answers show their judge scores,
a critique, and the retrieval trace; a per-answer button re-runs the judge
as a manual override.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

FINAL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FINAL_DIR))

from dotenv import load_dotenv  # noqa: E402

# The repo root's .env holds GOOGLE_API_KEY; load it explicitly so the app
# works no matter which directory Streamlit was started from.
load_dotenv(FINAL_DIR / ".env")

import streamlit as st  # noqa: E402

from agent import (  # noqa: E402
    JUDGE_MODEL,
    PASS_THRESHOLD,
    RECENT_YEARS_WINDOW,
    answer_query,
    create_research_agent,
    judge_response,
    parse_reference_map,
    space_reference_entries,
)
from pdf_export import build_answer_pdf, pdf_filename_for  # noqa: E402

st.set_page_config(
    page_title="Academic Research Assistant",
    page_icon="📚",
    layout="wide",
)


# ---------------------------------------------------------------- state ----

def init_state() -> None:
    if "chat" not in st.session_state:
        st.session_state.chat = []
    if "agent" not in st.session_state:
        st.session_state.agent = None
    if "library" not in st.session_state:
        st.session_state.library = None
    # Older sessions stored the ResearchTools wrapper here instead of the
    # vector store. Rebuild once so the sidebar's chunk count cannot crash.
    stale_library = st.session_state.library is not None and not hasattr(
        st.session_state.library, "chunk_count"
    )
    if stale_library:
        st.session_state.agent = None
        st.session_state.library = None


def get_agent():
    """Build the agent (and paper library) once per browser session."""
    if st.session_state.agent is None:
        if not os.getenv("GOOGLE_API_KEY"):
            return None
        with st.spinner("Loading research stack (embedding model + paper library)…"):
            agent, tools = create_research_agent()
        st.session_state.agent = agent
        st.session_state.library = tools.library  # create_research_agent returns tools
    return st.session_state.agent


def chat_history() -> list[dict]:
    """Prior turns as role/content pairs, for the model's conversation memory."""
    history: list[dict] = []
    for entry in st.session_state.chat:
        if entry["role"] == "user":
            history.append({"role": "user", "content": entry["content"]})
        elif entry["role"] == "assistant":
            history.append({"role": "assistant", "content": entry["content"]})
    return history


def prior_context_for(index: int | None = None) -> str:
    """Tool-result context from assistant turns before ``index`` (all of them if None).

    The judge for answer N should see the context available when that answer was
    produced, so ``index`` limits the scan to turns strictly before it.
    """
    entries = st.session_state.chat
    if index is not None:
        entries = entries[:index]
    parts = []
    for entry in entries:
        if entry["role"] == "assistant" and entry.get("context"):
            parts.append(f"[Prior turn]\n{entry['context'].strip()}")
    return "\n\n".join(parts)


def library_size() -> int:
    library = st.session_state.library
    return getattr(library, "chunk_count", 0) if library is not None else 0


# ---------------------------------------------------------------- render ---

def render_research_timeline(steps: list[str]) -> None:
    """Renders the agent's research steps as expandable entries.

    Each expander header shows the tool name and output size; the full text
    is revealed on click.
    """
    for i, step in enumerate(steps):
        tool_name = step.split(":", 1)[0] if ":" in step else "tool"
        with st.expander(f"Step {i+1}: {tool_name} ({len(step)} chars)"):
            st.code(step, language="text")


def score_badge(entry: dict) -> str:
    scores = entry.get("scores") or {}
    if not scores:
        return ""
    verdict = "✅ PASS" if entry.get("passed") else "⚠️ FLAGGED (low confidence)"
    parts = [
        f"**{verdict}** — correctness {scores['correctness']}/5 · "
        f"faithfulness {scores['faithfulness']}/5 · "
        f"relevance {scores['relevance']}/5 · "
        f"citations {scores['citation_accuracy']}/5 · "
        f"average {scores['average']:.2f}"
    ]
    if entry.get("corrections"):
        parts.append(
            f" · {entry['corrections']} correction"
            + ("s" if entry["corrections"] != 1 else "")
        )
    if entry.get("timing"):
        total = entry["timing"].get("total", 0)
        parts.append(f" · {total:.1f}s total")
    return "".join(parts)


def render_timing(timing: dict) -> None:
    """Display a breakdown of per-stage latency."""
    lines = []
    for stage in ("agent", "judge", "rewrite"):
        if stage in timing:
            lines.append(f"**{stage}**: {timing[stage]:.1f}s")
    if "total" in timing:
        lines.append(f"**total**: {timing['total']:.1f}s")
    st.markdown("\n".join(lines))


def _link_citations(text: str, id_map: dict[str, str]) -> str:
    """Replace [n] markers with clickable arXiv links when the ID is known."""
    def _replace(match: re.Match) -> str:
        n = match.group(1)
        if n in id_map:
            return f"[{n}](https://arxiv.org/abs/{id_map[n]})"
        return match.group(0)
    return re.sub(r"\[(\d+)\]", _replace, text)


def render_assistant_entry(index: int, entry: dict) -> None:
    content = space_reference_entries(entry["content"])
    # The References section is the only reliable place where [n] -> arXiv ID
    # is recorded, so the link map is parsed from it rather than from context.
    id_map = parse_reference_map(content)
    if id_map:
        content = _link_citations(content, id_map)
    with st.chat_message("assistant"):
        st.markdown(content)

        pdf_scores = {**(entry.get("scores") or {}), "passed": entry.get("passed")}
        pdf_bytes = build_answer_pdf(entry.get("query", ""), content, pdf_scores)
        st.download_button(
            "📄 Download PDF",
            data=pdf_bytes,
            file_name=pdf_filename_for(entry.get("query", "")),
            mime="application/pdf",
            key=f"pdf-download-{index}",
        )

        if entry.get("scores"):
            st.markdown(score_badge(entry))
        if entry.get("timing"):
            with st.expander("⏱️ Timing breakdown"):
                render_timing(entry["timing"])
        if not entry.get("passed", True):
            st.warning("This answer scored below the quality threshold and is flagged as low confidence.")

        if entry.get("critique"):
            with st.expander("Judge critique"):
                st.write(entry["critique"])

        if entry.get("tools"):
            with st.expander(f"🔍 Research Journey ({len(entry['tools'])} steps)"):
                render_research_timeline(entry["tools"])
        
        if entry.get("context"):
            with st.expander("📄 Full Source Context"):
                st.markdown(entry["context"])

        if st.button("Re-evaluate this answer", key=f"reeval-{index}"):
            scores = judge_response(
                entry["query"],
                entry["content"],
                entry.get("context", ""),
                prior_context=prior_context_for(index),
            )
            entry["scores"] = {
                "correctness": scores.correctness,
                "faithfulness": scores.faithfulness,
                "relevance": scores.relevance,
                "citation_accuracy": scores.citation_accuracy,
                "average": scores.average,
            }
            entry["critique"] = scores.critique
            entry["passed"] = scores.passed
            st.rerun()


def run_query(query: str) -> None:
    """Execute the full pipeline for one user question and render the result."""
    agent = get_agent()
    if agent is None:
        with st.chat_message("assistant"):
            st.error(
                "GOOGLE_API_KEY is not configured. Add it to the .env file in the "
                "repo root and reload the page."
            )
        return

    st.session_state.chat.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.write(query)

    with st.chat_message("assistant"):
        status = st.status("Researching…", expanded=True)

        def on_stage(label: str) -> None:
            status.update(label=label)
            status.write(label)

        try:
            evaluated = answer_query(
                agent,
                query,
                history=chat_history()[:-1],  # exclude the question just added
                on_stage=on_stage,
                prior_context=prior_context_for(),
            )
        except Exception as error:  # surface a readable note instead of a stack trace
            status.update(label="Failed", state="error")
            if "recursion" in str(error).casefold():
                st.error(
                    "The research agent used more model/tool rounds than the safety "
                    "budget allows and stopped without a final answer. Please try "
                    "again, or phrase the question more narrowly."
                )
            else:
                st.error(f"The research pipeline failed: {error}")
            return

        status.update(label="Done", state="complete")
        
        # Create the entry object first
        entry = {
            "role": "assistant",
            "content": evaluated.answer,
            "query": evaluated.query,
            "scores": {
                "correctness": evaluated.scores.correctness,
                "faithfulness": evaluated.scores.faithfulness,
                "relevance": evaluated.scores.relevance,
                "citation_accuracy": evaluated.scores.citation_accuracy,
                "average": evaluated.scores.average,
            },
            "critique": evaluated.scores.critique,
            "passed": evaluated.scores.passed,
            "corrections": evaluated.corrections,
            "tools": evaluated.tool_calls,
            "context": evaluated.retrieved_context,
            "timing": evaluated.timing,
        }
        st.session_state.chat.append(entry)
        
        # Use the centralized rendering logic for the current entry
        render_assistant_entry(len(st.session_state.chat) - 1, entry)


# ----------------------------------------------------------------- page ----

def main() -> None:
    init_state()

    st.title("📚 Academic Research Assistant")
    st.caption(
        "Ask questions about CS/AI research. Answers are grounded in arXiv papers "
        "and scored by an AI judge on correctness, faithfulness, relevance, and "
        "citation accuracy (pass threshold {PASS_THRESHOLD}/5)."
    )

    with st.sidebar:
        st.header("Scope")
        st.write(
            f"- Source: arXiv preprints (cs.AI, cs.LG, cs.CL)\n"
            f"- Recency: last {RECENT_YEARS_WINDOW} years preferred; older papers "
            "included for historical questions\n"
            "- No paywalled journals; non-academic topics are declined"
        )
        st.header("Evaluation")
        st.write(
            f"- Judge model: `{JUDGE_MODEL}`\n"
            f"- Pass threshold: {PASS_THRESHOLD}/5 average\n"
            "- Low-scoring answers are rewritten once and re-scored, then flagged"
        )
        st.write(f"Local paper library: {library_size()} indexed chunks")
        if st.button("Clear conversation"):
            st.session_state.chat = []
            st.rerun()

    for index, entry in enumerate(st.session_state.chat):
        if entry["role"] == "user":
            with st.chat_message("user"):
                st.write(entry["content"])
        else:
            render_assistant_entry(index, entry)

    if not st.session_state.chat:
        with st.chat_message("assistant"):
            st.info(
                "Try one of these, or ask your own CS/AI research question:\n\n"
                "- What are the main approaches to reinforcement learning for robotics?\n"
                "- Compare transformer-based models vs RNN-based models in NLP.\n"
                "- Find papers that cite the original transformer paper and improve attention.\n"
                "- Who are the most influential authors in graph neural networks?\n"
                "- Explain how contrastive learning works for beginners."
            )

    query = st.chat_input("Ask about CS/AI research…")
    if query:
        run_query(query.strip())


main()