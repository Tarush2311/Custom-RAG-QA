"""
state.py
--------
Defines the shared graph state for the Adaptive RAG Evaluation Engine.

All LangGraph nodes read from and write partial updates to this TypedDict.
"""

from __future__ import annotations

from typing import List

from langchain_core.documents import Document
from typing_extensions import TypedDict


class RAGState(TypedDict):
    """
    Shared state that flows through every node of the RAG graph.

    Fields
    ------
    question : str
        The user's current question (may be rewritten by the self-correction node).
    category : str
        Query category assigned by the router: "Simple" | "Technical" | "Ambiguous".
    documents : List[Document]
        Retrieved context documents used for generation.
    generation : str
        The LLM-drafted answer based on the retrieved documents.
    faithfulness_score : float
        LLM-as-a-judge score in [0.0, 1.0] measuring how grounded the
        generation is in the retrieved documents.
    retries : int
        Number of self-correction cycles completed so far. Capped at 3.
    """

    question: str
    category: str
    documents: List[Document]
    generation: str
    faithfulness_score: float
    retries: int
