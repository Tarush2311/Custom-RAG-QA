"""
main.py
-------
Entry point for the Adaptive RAG Evaluation Engine — IT Helpdesk edition.

Execution order
---------------
1. Load environment variables (OPENAI_API_KEY).
2. Run the ingestion pipeline (ingest.py) to populate the `it_helpdesk`
   Qdrant collection from synthetic_it_knowledge.csv.
   → Skipped automatically if the collection already has data.
3. Initialise the three Qdrant vector-store views (dense / sparse / hybrid)
   pointing at the now-populated collection.
4. Compile the Adaptive RAG LangGraph pipeline.
5. Run three IT helpdesk queries through the compiled graph and print a
   structured summary showing the router's category decision, retry count,
   faithfulness score, and the final generated answer.

Prerequisites
-------------
• Qdrant running locally:
    docker run -p 6333:6333 qdrant/qdrant
• synthetic_it_knowledge.csv in the project root.
• OPENAI_API_KEY in .env or exported in the shell.
"""

from __future__ import annotations

import logging
import os
import sys
from textwrap import indent, fill

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

from graph import build_graph
from ingest import COLLECTION_NAME, ingest_csv
from state import RAGState
from vector_store import setup_vector_stores

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Routing category → ANSI colour for terminal emphasis
# ---------------------------------------------------------------------------

_COLOUR = {
    "Simple":    "\033[92m",   # green
    "Technical": "\033[94m",   # blue
    "Ambiguous": "\033[93m",   # yellow
    "RESET":     "\033[0m",
}


def _colour(category: str) -> str:
    c = _COLOUR.get(category, "")
    r = _COLOUR["RESET"]
    return f"{c}{category}{r}" if c else category


# ---------------------------------------------------------------------------
# Test queries
# ---------------------------------------------------------------------------

TEST_QUERIES: list[dict] = [
    {
        "id": 1,
        "question": "Explain the company policy on resetting passwords.",
        "expected_category": "Simple",
    },
    {
        "id": 2,
        "question": "VPN connection failing with Cisco AnyConnect Error 442.",
        "expected_category": "Technical",
    },
    {
        "id": 3,
        "question": "I can't log in.",
        "expected_category": "Ambiguous",
    },
]

# ---------------------------------------------------------------------------
# Pretty-print helper
# ---------------------------------------------------------------------------

_WIDTH = 76
_DIVIDER_HEAVY = "═" * _WIDTH
_DIVIDER_LIGHT = "─" * _WIDTH


def _header(text: str) -> None:
    print(f"\n{_DIVIDER_HEAVY}")
    print(f"  {text}")
    print(_DIVIDER_HEAVY)


def _section(label: str, value: str, colour: str = "") -> None:
    reset = _COLOUR["RESET"] if colour else ""
    print(f"\n  {label}")
    print(f"  {colour}{value}{reset}")


def _print_result(query_meta: dict, state: RAGState) -> None:
    """Render a rich summary of one completed graph run."""
    qid = query_meta["id"]
    original_q = query_meta["question"]
    final_q = state["question"]     # may have been rewritten by self-correction
    category = state["category"]
    retries = state["retries"]
    score = state["faithfulness_score"]
    generation = state["generation"]
    doc_count = len(state["documents"])

    # ── Header ──────────────────────────────────────────────────────────────
    _header(f"Query {qid} of {len(TEST_QUERIES)}")

    # ── Routing diagnostics ──────────────────────────────────────────────────
    print(f"\n  {'ORIGINAL QUESTION':<22}: {original_q}")
    if final_q != original_q:
        print(f"  {'REWRITTEN QUESTION':<22}: {final_q}")

    print(f"  {'ROUTER CATEGORY':<22}: {_colour(category)}")
    print(f"  {'DOCS RETRIEVED':<22}: {doc_count}")
    print(f"  {'FAITHFULNESS SCORE':<22}: {score:.2f}  {'✓ accepted' if score >= 0.7 else '✗ below threshold'}")
    print(f"  {'SELF-CORRECTION RETRIES':<22}: {retries}")

    # ── Generated answer ────────────────────────────────────────────────────
    print(f"\n  {'─' * (_WIDTH - 2)}")
    print("  FINAL ANSWER")
    print(f"  {'─' * (_WIDTH - 2)}")
    # Wrap and indent the generation for readability
    wrapped = fill(generation, width=_WIDTH - 4)
    print(indent(wrapped, "    "))
    print(f"\n{_DIVIDER_LIGHT}\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    # ── 1. Environment ───────────────────────────────────────────────────────
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        logger.error(
            "OPENAI_API_KEY not found.  Add it to a .env file or export it "
            "in your shell before running this script."
        )
        sys.exit(1)

    # ── 2. Ingest CSV ────────────────────────────────────────────────────────
    print("\n" + "═" * _WIDTH)
    print("  ADAPTIVE RAG EVALUATION ENGINE — IT Helpdesk")
    print("═" * _WIDTH)

    logger.info("Step 1/4 — Running ingestion pipeline …")
    try:
        ingest_csv()   # skips automatically if collection already populated
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        sys.exit(1)
    except Exception as exc:
        logger.error(
            "Ingestion failed: %s\n"
            "Make sure Qdrant is running:  docker run -p 6333:6333 qdrant/qdrant",
            exc,
        )
        sys.exit(1)

    # ── 3. Vector stores ─────────────────────────────────────────────────────
    logger.info("Step 2/4 — Initialising vector store views …")
    try:
        stores = setup_vector_stores(
            collection_name=COLLECTION_NAME,
            seed_documents=None,   # collection already populated by ingest_csv
        )
    except Exception as exc:
        logger.error("Failed to connect to Qdrant: %s", exc)
        sys.exit(1)

    # ── 4. Compile graph ─────────────────────────────────────────────────────
    logger.info("Step 3/4 — Initialising LLM and compiling LangGraph pipeline …")
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, api_key=api_key)
    rag_graph = build_graph(llm=llm, stores=stores, retrieval_k=5)

    # ── 5. Run test queries ───────────────────────────────────────────────────
    logger.info("Step 4/4 — Running %d test queries …\n", len(TEST_QUERIES))

    results: list[dict] = []

    for query_meta in TEST_QUERIES:
        qid = query_meta["id"]
        question = query_meta["question"]
        logger.info("  [%d/%d] '%s'", qid, len(TEST_QUERIES), question)

        initial_state: RAGState = {
            "question": question,
            "category": "",
            "documents": [],
            "generation": "",
            "faithfulness_score": 0.0,
            "retries": 0,
        }

        try:
            final_state: RAGState = rag_graph.invoke(initial_state)
        except Exception as exc:
            logger.exception("Query %d failed: %s", qid, exc)
            continue

        _print_result(query_meta, final_state)

        results.append(
            {
                "id": qid,
                "question": question,
                "category": final_state["category"],
                "faithfulness_score": final_state["faithfulness_score"],
                "retries": final_state["retries"],
            }
        )

    # ── 6. Summary table ─────────────────────────────────────────────────────
    print("═" * _WIDTH)
    print("  ROUTING SUMMARY")
    print("═" * _WIDTH)
    print(f"  {'#':<4} {'Category':<12} {'Score':>6}  {'Retries':>7}  Question")
    print(f"  {'─'*4} {'─'*12} {'─'*6}  {'─'*7}  {'─'*38}")
    for r in results:
        cat = r["category"]
        print(
            f"  {r['id']:<4} {cat:<12} {r['faithfulness_score']:>6.2f}  "
            f"{r['retries']:>7}  {r['question'][:50]}"
        )
    print("═" * _WIDTH + "\n")


if __name__ == "__main__":
    main()
