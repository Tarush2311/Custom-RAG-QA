"""
graph.py
--------
Assembles and compiles the Adaptive RAG StateGraph.

Graph topology
--------------

    START
      │
      ▼
   [router]          ← classifies query category
      │
      ▼
  [retrieval]        ← adaptive retrieval (dense / sparse / multi-query hybrid)
      │
      ▼
  [generator]        ← standard RAG generation
      │
      ▼
  [evaluator]        ← LLM-as-a-judge faithfulness score
      │
      ├─ score ≥ 0.7 OR retries ≥ 3 ──► END
      │
      └─ score < 0.7 AND retries < 3 ──► [self_correction]
                                               │
                                               └──► [retrieval]  (loop)

The self-correction → retrieval back-edge creates the adaptive retry loop.
"""

from __future__ import annotations

import logging
from typing import Literal

from langchain_core.language_models import BaseChatModel
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from nodes import (
    make_evaluator_node,
    make_generator_node,
    make_retrieval_node,
    make_router_node,
    make_self_correction_node,
)
from state import RAGState
from vector_store import VectorStores

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Routing constants
# ---------------------------------------------------------------------------

FAITHFULNESS_THRESHOLD: float = 0.7
MAX_RETRIES: int = 3


# ---------------------------------------------------------------------------
# Conditional edge function
# ---------------------------------------------------------------------------

def _route_after_evaluation(
    state: RAGState,
) -> Literal["self_correction", "__end__"]:
    """
    Decide what to do after the evaluator node runs.

    Returns
    -------
    "self_correction"
        faithfulness_score < FAITHFULNESS_THRESHOLD AND retries < MAX_RETRIES.
        The graph will route to the self_correction node and loop back.
    "__end__"
        The answer is good enough OR we have exhausted all retries.
    """
    score = state["faithfulness_score"]
    retries = state["retries"]

    if score >= FAITHFULNESS_THRESHOLD:
        logger.info(
            "[Router/Eval] score=%.2f ≥ %.1f → END (answer accepted).",
            score,
            FAITHFULNESS_THRESHOLD,
        )
        return END

    if retries >= MAX_RETRIES:
        logger.info(
            "[Router/Eval] score=%.2f < %.1f but retries=%d ≥ %d → END (retry cap reached).",
            score,
            FAITHFULNESS_THRESHOLD,
            retries,
            MAX_RETRIES,
        )
        return END

    logger.info(
        "[Router/Eval] score=%.2f < %.1f, retries=%d → self_correction.",
        score,
        FAITHFULNESS_THRESHOLD,
        retries,
    )
    return "self_correction"


# ---------------------------------------------------------------------------
# Graph builder
# ---------------------------------------------------------------------------

def build_graph(
    llm: BaseChatModel,
    stores: VectorStores,
    retrieval_k: int = 5,
) -> CompiledStateGraph:
    """
    Construct and compile the Adaptive RAG StateGraph.

    Parameters
    ----------
    llm:
        A LangChain chat model (e.g. ``ChatOpenAI(model="gpt-4o-mini")``).
        All nodes share the same model instance; structured-output variants
        are derived per node via ``with_structured_output``.
    stores:
        A :class:`VectorStores` bundle from :func:`vector_store.setup_vector_stores`.
    retrieval_k:
        Number of documents to retrieve per query (default 5).

    Returns
    -------
    CompiledStateGraph
        A compiled LangGraph graph ready to be invoked with an initial state.
    """
    # ------------------------------------------------------------------
    # Instantiate node callables via factories (dependency injection)
    # ------------------------------------------------------------------
    router_node = make_router_node(llm)
    retrieval_node = make_retrieval_node(stores, llm, k=retrieval_k)
    generator_node = make_generator_node(llm)
    evaluator_node = make_evaluator_node(llm)
    self_correction_node = make_self_correction_node(llm)

    # ------------------------------------------------------------------
    # Build the StateGraph
    # ------------------------------------------------------------------
    graph = StateGraph(RAGState)

    # Register nodes
    graph.add_node("router", router_node)
    graph.add_node("retrieval", retrieval_node)
    graph.add_node("generator", generator_node)
    graph.add_node("evaluator", evaluator_node)
    graph.add_node("self_correction", self_correction_node)

    # Linear forward edges
    graph.add_edge(START, "router")
    graph.add_edge("router", "retrieval")
    graph.add_edge("retrieval", "generator")
    graph.add_edge("generator", "evaluator")

    # Conditional edge after evaluation: accept or retry
    graph.add_conditional_edges(
        "evaluator",
        _route_after_evaluation,
        {
            "self_correction": "self_correction",
            END: END,
        },
    )

    # Self-correction loops back to retrieval (with the rewritten question)
    graph.add_edge("self_correction", "retrieval")

    # ------------------------------------------------------------------
    # Compile
    # ------------------------------------------------------------------
    compiled = graph.compile()
    logger.info("Adaptive RAG graph compiled successfully.")
    return compiled
