"""
app.py
------
Streamlit chat UI for the Adaptive RAG Evaluation Engine (IT Helpdesk).

Features
--------
• Chat interface with message history for the current session.
• Per-message Pipeline Trace panel: router category, faithfulness score,
  docs retrieved, retry count, and filtered node logs.
• Sidebar: live stats (category breakdown, avg score) and a searchable
  history of every conversation ever run, loaded from conversations.jsonl.
• All conversations are persisted to conversations.jsonl on disk.

Run
---
    streamlit run app.py
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime
from typing import Any

import streamlit as st
from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Page config — must be the very first Streamlit call
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="IT Helpdesk · Adaptive RAG",
    page_icon="🖥️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS — clean dark-accent theme
# ---------------------------------------------------------------------------
st.markdown("""
<style>
/* ── Global ── */
[data-testid="stAppViewContainer"] { background: #0f1117; }
[data-testid="stSidebar"]          { background: #161b22; border-right: 1px solid #30363d; }

/* ── Chat bubbles ── */
[data-testid="stChatMessage"] {
    border-radius: 12px;
    padding: 4px 8px;
    margin-bottom: 4px;
}

/* ── Metric cards ── */
[data-testid="stMetric"] {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 10px;
    padding: 12px 16px !important;
}
[data-testid="stMetricValue"] { font-size: 1.4rem !important; }

/* ── Category badge ── */
.badge {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 12px;
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.5px;
}
.badge-simple    { background: #166534; color: #bbf7d0; }
.badge-technical { background: #1e3a5f; color: #bfdbfe; }
.badge-ambiguous { background: #78350f; color: #fde68a; }
.badge-unknown   { background: #374151; color: #d1d5db; }

/* ── Log block ── */
.log-block {
    background: #0d1117;
    border: 1px solid #30363d;
    border-radius: 8px;
    padding: 10px 14px;
    font-family: 'JetBrains Mono', 'Fira Code', monospace;
    font-size: 0.78rem;
    line-height: 1.6;
    color: #8b949e;
    max-height: 260px;
    overflow-y: auto;
}
.log-router      { color: #79c0ff; }
.log-retrieval   { color: #7ee787; }
.log-generator   { color: #ffa657; }
.log-evaluator   { color: #d2a8ff; }
.log-correction  { color: #f78166; }
.log-routing     { color: #e3b341; }

/* ── Score bar ── */
.score-bar-wrap { height: 6px; background: #21262d; border-radius: 3px; margin-top: 4px; }
.score-bar      { height: 6px; border-radius: 3px; }

/* ── History item ── */
.hist-item {
    background: #1c2128;
    border: 1px solid #30363d;
    border-radius: 8px;
    padding: 8px 12px;
    margin-bottom: 6px;
    font-size: 0.82rem;
}
.hist-q   { font-weight: 600; color: #e6edf3; margin-bottom: 4px; }
.hist-meta{ color: #8b949e; font-size: 0.75rem; }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Conversation persistence
# ---------------------------------------------------------------------------

CONV_LOG = "conversations.jsonl"


def save_turn(entry: dict) -> None:
    with open(CONV_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def load_history() -> list[dict]:
    if not os.path.exists(CONV_LOG):
        return []
    with open(CONV_LOG, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# ---------------------------------------------------------------------------
# Custom log handler — captures pipeline node logs per query
# ---------------------------------------------------------------------------

# Keywords that identify each node's log prefix
_NODE_KEYWORDS = {
    "[Router]": "router",
    "[Retrieval": "retrieval",
    "[Generator]": "generator",
    "[Evaluator]": "evaluator",
    "[Self-Correction]": "correction",
    "[Router/Eval]": "routing",
}

# Noisy lines we want to suppress in the UI
_NOISE = ("HTTP Request", "Fetching", "it/s]", "0%|", "100%|", "Disabling parallelism")


class UILogCapture(logging.Handler):
    """Captures log records into a list; filters HTTP noise."""

    def __init__(self) -> None:
        super().__init__()
        self.records: list[dict] = []
        self.setFormatter(logging.Formatter("%(message)s"))

    def emit(self, record: logging.LogRecord) -> None:
        msg = self.format(record)
        if any(n in msg for n in _NOISE):
            return
        node = "info"
        for kw, label in _NODE_KEYWORDS.items():
            if kw in msg:
                node = label
                break
        self.records.append({"node": node, "msg": msg})


# ---------------------------------------------------------------------------
# Pipeline initialisation (cached — runs once per Streamlit session)
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="🔧 Initialising RAG pipeline…")
def init_pipeline():
    """
    Loads env, ensures the Qdrant collection is populated, builds the
    LangGraph pipeline, and returns the compiled graph.
    Called once and cached for the lifetime of the Streamlit server process.
    """
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        st.error(
            "**OPENAI_API_KEY not found.**  "
            "Add it to a `.env` file in the project root and restart the app.",
            icon="🔑",
        )
        st.stop()

    # Local imports to avoid circular import at module level
    from graph import build_graph
    from ingest import COLLECTION_NAME, ingest_csv
    from vector_store import setup_vector_stores
    from langchain_openai import ChatOpenAI

    # Ensure collection is populated (idempotent)
    ingest_csv()

    stores = setup_vector_stores(collection_name=COLLECTION_NAME)
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, api_key=api_key)
    graph = build_graph(llm=llm, stores=stores, retrieval_k=5)
    return graph


# ---------------------------------------------------------------------------
# UI helpers
# ---------------------------------------------------------------------------

def _category_badge(category: str) -> str:
    css = {
        "Simple": "badge-simple",
        "Technical": "badge-technical",
        "Ambiguous": "badge-ambiguous",
    }.get(category, "badge-unknown")
    return f'<span class="badge {css}">{category or "—"}</span>'


def _score_bar(score: float) -> str:
    pct = int(score * 100)
    colour = "#22c55e" if score >= 0.7 else "#f59e0b" if score >= 0.4 else "#ef4444"
    return (
        f'<div class="score-bar-wrap">'
        f'<div class="score-bar" style="width:{pct}%;background:{colour};"></div>'
        f"</div>"
    )


def _render_logs(logs: list[dict]) -> str:
    css_map = {
        "router": "log-router",
        "retrieval": "log-retrieval",
        "generator": "log-generator",
        "evaluator": "log-evaluator",
        "correction": "log-correction",
        "routing": "log-routing",
        "info": "",
    }
    lines = []
    for rec in logs:
        cls = css_map.get(rec["node"], "")
        msg = rec["msg"].replace("<", "&lt;").replace(">", "&gt;")
        span = f'<span class="{cls}">{msg}</span>' if cls else msg
        lines.append(span)
    return '<div class="log-block">' + "<br>".join(lines) + "</div>"


def _render_trace(meta: dict, auto_open: bool = False) -> None:
    """Render the four metrics + log block inside an expander."""
    with st.expander("🔬 Pipeline Trace", expanded=auto_open):
        c1, c2, c3, c4 = st.columns(4)
        cat = meta.get("category", "")
        score = meta.get("faithfulness_score", 0.0)
        docs = meta.get("docs_retrieved", 0)
        retries = meta.get("retries", 0)

        c1.markdown(f"**Router**<br>{_category_badge(cat)}", unsafe_allow_html=True)
        c2.metric("Faithfulness", f"{score:.2f}", delta=None)
        c3.metric("Docs Retrieved", docs)
        c4.metric("Retries", retries)

        # Score bar
        st.markdown(_score_bar(score), unsafe_allow_html=True)

        if meta.get("logs"):
            st.markdown("**Node logs**", unsafe_allow_html=True)
            st.markdown(_render_logs(meta["logs"]), unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

def render_sidebar(history: list[dict]) -> None:
    with st.sidebar:
        st.markdown("## 🖥️ IT Helpdesk")
        st.caption("Adaptive RAG · LangGraph · Qdrant")
        st.divider()

        # ── Live stats ────────────────────────────────────────────────────
        total = len(history)
        st.markdown("### 📊 Stats")
        col_a, col_b = st.columns(2)
        col_a.metric("Total queries", total)
        if total:
            avg_score = sum(h.get("faithfulness_score", 0) for h in history) / total
            col_b.metric("Avg score", f"{avg_score:.2f}")

        if total:
            cats = [h.get("category", "") for h in history]
            col1, col2, col3 = st.columns(3)
            col1.metric("Simple", cats.count("Simple"))
            col2.metric("Technical", cats.count("Technical"))
            col3.metric("Ambiguous", cats.count("Ambiguous"))

        st.divider()

        # ── Search / filter ───────────────────────────────────────────────
        st.markdown("### 📜 Conversation History")
        search = st.text_input("Search history", placeholder="keyword…", label_visibility="collapsed")
        filtered = [
            h for h in reversed(history)
            if not search or search.lower() in h.get("question", "").lower()
               or search.lower() in h.get("answer", "").lower()
        ][:40]   # cap at 40 most recent matches

        if not filtered:
            st.caption("No conversations yet." if not history else "No matches found.")
        else:
            for h in filtered:
                cat = h.get("category", "")
                score = h.get("faithfulness_score", 0.0)
                ts = h.get("timestamp", "")[:16].replace("T", " ")
                q = h.get("question", "")
                ans = h.get("answer", "")

                badge = _category_badge(cat)
                score_color = "#22c55e" if score >= 0.7 else "#f59e0b"
                st.markdown(
                    f'<div class="hist-item">'
                    f'<div class="hist-q">{q[:60]}{"…" if len(q) > 60 else ""}</div>'
                    f'<div class="hist-meta">'
                    f'{badge} &nbsp; '
                    f'<span style="color:{score_color}">▲ {score:.2f}</span> &nbsp; '
                    f'<span>{ts}</span>'
                    f"</div></div>",
                    unsafe_allow_html=True,
                )
                with st.expander("Answer", expanded=False):
                    st.write(ans)

        st.divider()
        if st.button("🗑️ Clear session chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()


# ---------------------------------------------------------------------------
# Session state bootstrap
# ---------------------------------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []   # [{role, content, meta?}]


# ---------------------------------------------------------------------------
# Main layout
# ---------------------------------------------------------------------------

history = load_history()
render_sidebar(history)

# ── Header ───────────────────────────────────────────────────────────────────
st.markdown("## IT Helpdesk Assistant")
st.caption(
    "Ask any IT question — the pipeline automatically routes to **dense**, **sparse**, "
    "or **hybrid + multi-query** retrieval based on your query type."
)
st.divider()

# ── Replay existing session messages ──────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"], avatar="🧑" if msg["role"] == "user" else "🤖"):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("meta"):
            _render_trace(msg["meta"], auto_open=False)

# ── Chat input ────────────────────────────────────────────────────────────
if prompt := st.chat_input("Ask an IT question (e.g. 'How do I reset my VPN credentials?')"):

    # Display the user's message immediately
    with st.chat_message("user", avatar="🧑"):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    # ── Run the pipeline ───────────────────────────────────────────────
    with st.chat_message("assistant", avatar="🤖"):

        status_placeholder = st.empty()
        answer = ""
        meta: dict[str, Any] = {}

        # Attach log capture to the root logger for the duration of this call
        capture = UILogCapture()
        root_logger = logging.getLogger()
        root_logger.addHandler(capture)

        try:
            with st.spinner("Thinking — routing → retrieving → generating → evaluating…"):
                from state import RAGState

                graph = init_pipeline()
                initial_state: RAGState = {
                    "question": prompt,
                    "category": "",
                    "documents": [],
                    "generation": "",
                    "faithfulness_score": 0.0,
                    "retries": 0,
                }
                final_state: RAGState = graph.invoke(initial_state)

            answer = final_state["generation"]
            meta = {
                "category": final_state["category"],
                "faithfulness_score": final_state["faithfulness_score"],
                "docs_retrieved": len(final_state["documents"]),
                "retries": final_state["retries"],
                "logs": capture.records,
            }

        except Exception as exc:
            answer = f"**Error:** {exc}\n\nCheck that Qdrant is running and your API key is valid."
            meta = {"logs": capture.records, "category": "", "faithfulness_score": 0.0,
                    "docs_retrieved": 0, "retries": 0}
        finally:
            root_logger.removeHandler(capture)

        # Display answer
        st.markdown(answer)

        # Pipeline trace (auto-open for the freshest reply)
        _render_trace(meta, auto_open=True)

    # ── Persist ──────────────────────────────────────────────────────
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "meta": meta,
    })

    save_turn({
        "timestamp": datetime.now().isoformat(),
        "question": prompt,
        "answer": answer,
        "category": meta.get("category", ""),
        "faithfulness_score": meta.get("faithfulness_score", 0.0),
        "docs_retrieved": meta.get("docs_retrieved", 0),
        "retries": meta.get("retries", 0),
    })

    # Rerun so the sidebar stats update with the new entry
    st.rerun()
