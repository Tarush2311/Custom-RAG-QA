"""
vector_store.py
---------------
Returns three view objects over the same Qdrant collection — one per
retrieval mode — so that the retrieval node can choose the right strategy
based on the router's query category.

Dense embeddings  : OpenAI text-embedding-3-small (1536d)
Sparse embeddings : FastEmbedSparse with Qdrant/bm25

IMPORTANT: The collection is expected to already exist and be populated
(created by ingest.py).  This module does NOT create or seed collections;
it only opens views over an existing one.

Qdrant must be reachable at http://localhost:6333 (default Docker port).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_qdrant import FastEmbedSparse, QdrantVectorStore, RetrievalMode
from qdrant_client import QdrantClient
from langchain_core.documents import Document
from typing import List, Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

QDRANT_URL: str = "http://localhost:6333"
DENSE_MODEL: str = "BAAI/bge-small-en-v1.5"
SPARSE_MODEL: str = "Qdrant/bm25"


# ---------------------------------------------------------------------------
# Container returned to the rest of the application
# ---------------------------------------------------------------------------

@dataclass
class VectorStores:
    """
    Holds three views over the same Qdrant collection.

    dense  – pure semantic search (cosine similarity on OpenAI embeddings).
    sparse – pure keyword / BM25 search (SPLADE via FastEmbed).
    hybrid – fused dense + sparse search (Reciprocal Rank Fusion).
    """

    dense: QdrantVectorStore
    sparse: QdrantVectorStore
    hybrid: QdrantVectorStore


# ---------------------------------------------------------------------------
# Public setup function
# ---------------------------------------------------------------------------

def setup_vector_stores(
    collection_name: str,
    seed_documents: Optional[List[Document]] = None,
) -> VectorStores:
    """
    Open three retrieval-mode views over an existing Qdrant collection.

    If *seed_documents* is supplied the documents are upserted first (useful
    for the legacy demo corpus in main.py).  For normal production use —
    where the collection has already been populated by ``ingest.py`` — pass
    ``seed_documents=None``.

    The vector / sparse-vector names are intentionally NOT hardcoded here.
    Instead, the same embedder instances are passed to every store so that
    ``langchain-qdrant`` can derive the correct internal names automatically,
    guaranteeing consistency with however the collection was originally created.

    Parameters
    ----------
    collection_name:
        Name of the Qdrant collection to open views on.
    seed_documents:
        Optional list of documents to upsert before opening the views.

    Returns
    -------
    VectorStores
        Dataclass with ``.dense``, ``.sparse``, and ``.hybrid`` stores.
    """
    client = QdrantClient(url=QDRANT_URL)

    # Shared embedder objects — must be identical across all three views so
    # the library resolves the same internal vector names in every call.
    dense_embedder = FastEmbedEmbeddings(model_name=DENSE_MODEL)
    sparse_embedder = FastEmbedSparse(model_name=SPARSE_MODEL)

    # ------------------------------------------------------------------
    # Optional seeding (legacy demo path only)
    # ------------------------------------------------------------------
    if seed_documents:
        logger.info(
            "Seeding %d documents into '%s' via hybrid store …",
            len(seed_documents),
            collection_name,
        )
        QdrantVectorStore.from_documents(
            documents=seed_documents,
            embedding=dense_embedder,
            sparse_embedding=sparse_embedder,
            url=QDRANT_URL,
            collection_name=collection_name,
            retrieval_mode=RetrievalMode.HYBRID,
            force_recreate=False,
        )
        logger.info("Seeding complete.")

    # ------------------------------------------------------------------
    # Three read views over the collection
    # ------------------------------------------------------------------
    # NOTE: vector_name / sparse_vector_name are intentionally omitted so
    # langchain-qdrant infers them from the embedder objects, matching
    # whatever names were used during collection creation in ingest.py.

    dense_store = QdrantVectorStore(
        client=client,
        collection_name=collection_name,
        embedding=dense_embedder,
        retrieval_mode=RetrievalMode.DENSE,
    )

    sparse_store = QdrantVectorStore(
        client=client,
        collection_name=collection_name,
        embedding=dense_embedder,
        sparse_embedding=sparse_embedder,
        retrieval_mode=RetrievalMode.SPARSE,
    )

    hybrid_store = QdrantVectorStore(
        client=client,
        collection_name=collection_name,
        embedding=dense_embedder,
        sparse_embedding=sparse_embedder,
        retrieval_mode=RetrievalMode.HYBRID,
    )

    logger.info(
        "Vector store views opened for collection '%s' (dense / sparse / hybrid).",
        collection_name,
    )
    return VectorStores(dense=dense_store, sparse=sparse_store, hybrid=hybrid_store)
