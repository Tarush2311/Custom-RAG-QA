"""
nodes.py
--------
All five LangGraph node functions for the Adaptive RAG Evaluation Engine.

Each node is built via a factory function that closes over its dependencies
(LLM, vector stores), making each node a pure callable
``(state: RAGState) -> dict`` that LangGraph can invoke directly.

Nodes
-----
1. router_node         – classifies the query into Simple / Technical / Ambiguous
2. retrieval_node      – adaptive retrieval strategy per category
3. generator_node      – standard RAG generation
4. evaluator_node      – LLM-as-a-judge faithfulness scoring
5. self_correction_node – rewrites the question when faithfulness is too low
"""

from __future__ import annotations

import logging
from textwrap import dedent
from typing import Callable, List, Literal

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from state import RAGState
from vector_store import VectorStores

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Pydantic schemas for structured LLM outputs
# ---------------------------------------------------------------------------

class QueryCategory(BaseModel):
    """Structured output for the router node."""

    category: Literal["Simple", "Technical", "Ambiguous"] = Field(
        description=(
            "Simple   – general knowledge / conceptual question answerable with "
            "broad semantic search.\n"
            "Technical – precise, domain-specific question where keyword accuracy "
            "matters (e.g. API names, error codes, config options).\n"
            "Ambiguous – unclear, multi-intent, or vague question that benefits "
            "from query expansion."
        )
    )
    reasoning: str = Field(description="One-sentence explanation of the classification.")


class QueryVariations(BaseModel):
    """Three semantically distinct rewrites of an ambiguous query."""

    variations: List[str] = Field(
        description="Exactly three distinct phrasings of the original query.",
        min_length=3,
        max_length=3,
    )


class FaithfulnessResult(BaseModel):
    """Structured faithfulness score from the LLM judge."""

    score: float = Field(
        ge=0.0,
        le=1.0,
        description=(
            "Faithfulness score in [0.0, 1.0].  1.0 means every claim in the "
            "answer is directly supported by the provided context.  0.0 means "
            "the answer is entirely hallucinated."
        ),
    )
    reasoning: str = Field(
        description="Brief explanation citing specific claims that are or are not supported."
    )


class RewrittenQuestion(BaseModel):
    """A more specific rewrite of the original question for self-correction."""

    rewritten_question: str = Field(
        description=(
            "A rewritten version of the original question that is more specific, "
            "uses different keywords, or disambiguates intent to help retrieve "
            "better supporting documents on the next attempt."
        )
    )


# ---------------------------------------------------------------------------
# 1. Router Node
# ---------------------------------------------------------------------------

def make_router_node(llm: BaseChatModel) -> Callable[[RAGState], dict]:
    """
    Factory that returns a router node bound to *llm*.

    The node uses ``with_structured_output`` to force the model to return a
    :class:`QueryCategory` with one of three allowed literals.
    """
    structured_llm = llm.with_structured_output(QueryCategory)

    def router_node(state: RAGState) -> dict:
        """Classify the question and write ``category`` to state."""
        logger.info("[Router] Classifying question: '%s'", state["question"])

        system = SystemMessage(content=dedent("""\
            You are a query classification expert.  Analyse the user's question
            and assign exactly one category:
              • Simple   – broad conceptual question, semantic search is sufficient.
              • Technical – precise question where exact keyword / token matching
                            matters (API names, error codes, configuration keys, etc.).
              • Ambiguous – unclear intent, multiple possible interpretations, or
                            too vague to answer with a single search.
            Be concise in your reasoning.
        """))
        human = HumanMessage(content=f"Question: {state['question']}")

        result: QueryCategory = structured_llm.invoke([system, human])
        logger.info("[Router] → category=%s | reason=%s", result.category, result.reasoning)

        return {"category": result.category}

    return router_node


# ---------------------------------------------------------------------------
# 2. Retrieval Node
# ---------------------------------------------------------------------------

def make_retrieval_node(
    stores: VectorStores,
    llm: BaseChatModel,
    k: int = 5,
) -> Callable[[RAGState], dict]:
    """
    Factory that returns a retrieval node with access to all three store views.

    Strategy per category
    ----------------------
    Simple    → dense-only (semantic similarity).
    Technical → sparse-only (BM25 / keyword).
    Ambiguous → hybrid search with multi-query expansion (3 variants, merged).
    """
    variation_llm = llm.with_structured_output(QueryVariations)

    def _deduplicate(docs: List[Document]) -> List[Document]:
        """Remove duplicate documents by page_content hash."""
        seen: set[int] = set()
        unique: List[Document] = []
        for doc in docs:
            key = hash(doc.page_content)
            if key not in seen:
                seen.add(key)
                unique.append(doc)
        return unique

    def _multi_query_retrieve(question: str) -> List[Document]:
        """Generate 3 query variants, retrieve for each, then deduplicate."""
        system = SystemMessage(content=dedent("""\
            You are a search query optimiser.  Given a user's ambiguous question,
            produce exactly three distinct reformulations that capture different
            possible interpretations or angles.  Each variation should be a
            complete, self-contained question.
        """))
        human = HumanMessage(content=f"Original question: {question}")

        result: QueryVariations = variation_llm.invoke([system, human])
        logger.info("[Retrieval/Multi-query] Variants: %s", result.variations)

        all_docs: List[Document] = []
        for variant in result.variations:
            docs = stores.hybrid.similarity_search(variant, k=k)
            all_docs.extend(docs)

        return _deduplicate(all_docs)

    def retrieval_node(state: RAGState) -> dict:
        """
        Retrieve documents using the strategy appropriate for the query category.
        Writes ``documents`` to state.
        """
        question = state["question"]
        category = state["category"]
        logger.info("[Retrieval] category=%s | question='%s'", category, question)

        if category == "Simple":
            # Dense semantic search – captures conceptual similarity
            docs = stores.dense.similarity_search(question, k=k)

        elif category == "Technical":
            # Sparse BM25 search – captures exact keyword / token matches
            docs = stores.sparse.similarity_search(question, k=k)

        else:  # "Ambiguous"
            # Multi-query expansion over hybrid index
            docs = _multi_query_retrieve(question)

        logger.info("[Retrieval] Retrieved %d document(s).", len(docs))
        return {"documents": docs}

    return retrieval_node


# ---------------------------------------------------------------------------
# 3. Generator Node
# ---------------------------------------------------------------------------

def make_generator_node(llm: BaseChatModel) -> Callable[[RAGState], dict]:
    """
    Factory returning a standard RAG generation node.

    Concatenates retrieved document content into a context block, then asks
    the model to answer the question faithfully.
    """

    def generator_node(state: RAGState) -> dict:
        """Draft an answer grounded in the retrieved documents."""
        question = state["question"]
        docs = state["documents"]

        context = "\n\n---\n\n".join(
            f"[Doc {i + 1}]\n{doc.page_content}" for i, doc in enumerate(docs)
        )

        system = SystemMessage(content=dedent("""\
            You are a precise and helpful assistant.  Answer the user's question
            using ONLY the information present in the provided context documents.
            If the context does not contain enough information to answer fully,
            say so explicitly – do NOT fabricate facts.
            Be concise and cite the relevant document numbers where appropriate.
        """))
        human = HumanMessage(
            content=f"Context:\n{context}\n\nQuestion: {question}"
        )

        response = llm.invoke([system, human])
        generation = response.content
        logger.info("[Generator] Generated answer (%d chars).", len(generation))
        return {"generation": generation}

    return generator_node


# ---------------------------------------------------------------------------
# 4. Evaluator Node (LLM-as-a-Judge)
# ---------------------------------------------------------------------------

def make_evaluator_node(llm: BaseChatModel) -> Callable[[RAGState], dict]:
    """
    Factory returning an LLM-as-a-judge faithfulness evaluation node.

    The judge receives:
      • The retrieved context documents.
      • The generated answer.

    It returns a :class:`FaithfulnessResult` with a float score in [0.0, 1.0].

    Score semantics
    ---------------
    1.0  All claims in the answer are directly supported by the context.
    0.7  Most claims supported; minor unsupported elaborations present.
    < 0.7 Significant hallucinations detected → triggers self-correction.
    0.0  Answer is entirely fabricated.
    """
    judge_llm = llm.with_structured_output(FaithfulnessResult)

    def evaluator_node(state: RAGState) -> dict:
        """Score the faithfulness of the generation against the documents."""
        generation = state["generation"]
        docs = state["documents"]

        context = "\n\n---\n\n".join(
            f"[Doc {i + 1}]\n{doc.page_content}" for i, doc in enumerate(docs)
        )

        system = SystemMessage(content=dedent("""\
            You are a strict faithfulness judge for a Retrieval-Augmented Generation system.

            Your task is to assess whether the provided ANSWER is FAITHFUL to the
            provided CONTEXT DOCUMENTS.

            Faithfulness means: every factual claim made in the answer must be
            explicitly or implicitly supported by the context.  Paraphrasing is fine;
            inventing facts that are absent from the context is NOT.

            Scoring guide
            -------------
            1.0 – Every claim is directly supported; no hallucinations.
            0.8 – Mostly supported; 1-2 minor unsupported details.
            0.6 – Some support, but notable claims lack grounding.
            0.4 – More than half the answer lacks contextual support.
            0.2 – Most of the answer is hallucinated.
            0.0 – The answer is entirely fabricated or contradicts the context.

            Be critical.  Give your score as a float and provide brief reasoning.
        """))
        human = HumanMessage(
            content=(
                f"CONTEXT DOCUMENTS:\n{context}\n\n"
                f"ANSWER TO EVALUATE:\n{generation}"
            )
        )

        result: FaithfulnessResult = judge_llm.invoke([system, human])
        logger.info(
            "[Evaluator] faithfulness_score=%.2f | reason=%s",
            result.score,
            result.reasoning,
        )
        return {"faithfulness_score": result.score}

    return evaluator_node


# ---------------------------------------------------------------------------
# 5. Self-Correction Node
# ---------------------------------------------------------------------------

def make_self_correction_node(llm: BaseChatModel) -> Callable[[RAGState], dict]:
    """
    Factory returning a self-correction node.

    When the evaluator flags a low faithfulness score this node:
      1. Uses the LLM to rewrite the question to be more specific / targeted.
      2. Increments the retry counter.

    The rewritten question is written back to ``state["question"]`` so the
    retrieval node picks it up on the next cycle.
    """
    rewrite_llm = llm.with_structured_output(RewrittenQuestion)

    def self_correction_node(state: RAGState) -> dict:
        """Rewrite the question and increment the retry counter."""
        original_question = state["question"]
        failed_generation = state["generation"]
        score = state["faithfulness_score"]
        retries = state["retries"]

        logger.info(
            "[Self-Correction] Retry #%d | score=%.2f | rewriting question …",
            retries + 1,
            score,
        )

        system = SystemMessage(content=dedent("""\
            You are an expert at reformulating search queries to improve
            retrieval quality in a RAG pipeline.

            The current question produced an answer with low faithfulness
            (the model hallucinated or lacked sufficient grounding).

            Your job: rewrite the original question so that it is:
              • More specific and unambiguous.
              • Uses different or more precise keywords.
              • Focuses on a single clear information need.
              • More likely to surface relevant documents on the next retrieval pass.

            Return ONLY the rewritten question – no preamble.
        """))
        human = HumanMessage(
            content=(
                f"Original question: {original_question}\n\n"
                f"Failed answer (low faithfulness – score {score:.2f}):\n"
                f"{failed_generation}"
            )
        )

        result: RewrittenQuestion = rewrite_llm.invoke([system, human])
        logger.info(
            "[Self-Correction] Rewritten question: '%s'", result.rewritten_question
        )

        return {
            "question": result.rewritten_question,
            "retries": retries + 1,
        }

    return self_correction_node
