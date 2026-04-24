"""
ingest.py
---------
Ingestion pipeline for the "Synthetic IT-Related Knowledge Items" dataset.

Steps
-----
1. Load synthetic_it_knowledge.csv with pandas (robust to encoding quirks).
2. Build a LangChain Document per row, using `knowledge_item_text` as the
   page content and every other column as metadata.
3. Chunk documents with RecursiveCharacterTextSplitter (500 / 50).
4. Connect to local Qdrant and upsert chunks into the `it_helpdesk` collection
   using the same Hybrid Search setup (dense: text-embedding-3-small,
   sparse: FastEmbedSparse / BM25).
5. Skip ingestion entirely if the collection already exists and is non-empty.

Usage
-----
    python ingest.py                         # uses default CSV path
    python ingest.py path/to/other.csv       # custom path

Or import and call from another module:
    from ingest import ingest_csv
    ingest_csv()
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import List, Optional

import pandas as pd
from langchain_core.documents import Document
from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_qdrant import FastEmbedSparse, QdrantVectorStore, RetrievalMode
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

logger = logging.getLogger(__name__)

DEFAULT_CSV_PATH: str = "synthetic_knowledge_items.csv"
COLLECTION_NAME: str = "it_helpdesk"
QDRANT_URL: str = "http://localhost:6333"

DENSE_MODEL: str = "BAAI/bge-small-en-v1.5"
SPARSE_MODEL: str = "Qdrant/bm25"

CHUNK_SIZE: int = 500
CHUNK_OVERLAP: int = 50

CONTENT_COLUMN: str = "ki_text"


# ---------------------------------------------------------------------------
# Step 1 – Load CSV → LangChain Documents
# ---------------------------------------------------------------------------

def load_documents_from_csv(csv_path: str | Path) -> List[Document]:
    """
    Read the CSV and convert each row into a :class:`Document`.

    The ``knowledge_item_text`` column becomes ``page_content``; every other
    column is stored in ``metadata``.  Rows where ``knowledge_item_text`` is
    empty or NaN are silently skipped.

    Parameters
    ----------
    csv_path:
        Path to the CSV file.

    Returns
    -------
    List[Document]
        One document per valid row.
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"CSV file not found at '{csv_path.resolve()}'.\n"
            "Place synthetic_it_knowledge.csv in the project root, or pass the "
            "correct path to ingest_csv()."
        )

    logger.info("Loading CSV from '%s' …", csv_path)
    df = pd.read_csv(csv_path, encoding="utf-8", encoding_errors="replace")
    logger.info("Loaded %d rows with columns: %s", len(df), list(df.columns))

    if CONTENT_COLUMN not in df.columns:
        raise ValueError(
            f"Expected column '{CONTENT_COLUMN}' not found in CSV.\n"
            f"Available columns: {list(df.columns)}"
        )

    # Identify metadata columns (everything except the main content column)
    meta_columns = [c for c in df.columns if c != CONTENT_COLUMN]

    documents: List[Document] = []
    skipped = 0
    for _, row in df.iterrows():
        text = row[CONTENT_COLUMN]

        # Skip rows with no usable text
        if pd.isna(text) or not str(text).strip():
            skipped += 1
            continue

        # Build metadata dict from remaining columns; convert NaN → None
        metadata = {
            col: (None if pd.isna(row[col]) else row[col])
            for col in meta_columns
        }

        documents.append(Document(page_content=str(text).strip(), metadata=metadata))

    logger.info(
        "Built %d documents from CSV (%d rows skipped due to empty content).",
        len(documents),
        skipped,
    )
    return documents


# ---------------------------------------------------------------------------
# Step 2 – Chunk documents
# ---------------------------------------------------------------------------

def chunk_documents(documents: List[Document]) -> List[Document]:
    """
    Split documents with :class:`RecursiveCharacterTextSplitter`.

    Chunk metadata is preserved from the parent document.

    Parameters
    ----------
    documents:
        Raw documents loaded from the CSV.

    Returns
    -------
    List[Document]
        Chunked documents ready for embedding.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        # Keep paragraph / sentence / word boundaries in priority order
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = splitter.split_documents(documents)
    logger.info(
        "Chunking complete: %d documents → %d chunks (size=%d, overlap=%d).",
        len(documents),
        len(chunks),
        CHUNK_SIZE,
        CHUNK_OVERLAP,
    )
    return chunks


# ---------------------------------------------------------------------------
# Step 3 – Check whether the collection already has data
# ---------------------------------------------------------------------------

def _collection_is_populated(client: QdrantClient, collection_name: str) -> bool:
    """
    Return ``True`` if *collection_name* exists in Qdrant **and** has at least
    one indexed vector, so we can skip re-ingestion on subsequent runs.
    """
    existing = {c.name for c in client.get_collections().collections}
    if collection_name not in existing:
        return False

    info = client.get_collection(collection_name)
    count = info.points_count or 0
    logger.info(
        "Collection '%s' exists with %d point(s).", collection_name, count
    )
    return count > 0


# ---------------------------------------------------------------------------
# Step 4 – Upsert into Qdrant with Hybrid embeddings
# ---------------------------------------------------------------------------

def upsert_to_qdrant(chunks: List[Document], collection_name: str = COLLECTION_NAME) -> None:
    """
    Embed *chunks* with both dense (OpenAI) and sparse (BM25 via FastEmbed)
    embedders and upsert them into a Qdrant collection configured for Hybrid
    Search.

    The collection is created (or re-used) by ``QdrantVectorStore.from_documents``,
    which handles the vector config automatically.

    Parameters
    ----------
    chunks:
        Chunked documents to upsert.
    collection_name:
        Target Qdrant collection name.
    """
    logger.info(
        "Upserting %d chunks into Qdrant collection '%s' …", len(chunks), collection_name
    )

    dense_embedder = FastEmbedEmbeddings(model_name=DENSE_MODEL)
    sparse_embedder = FastEmbedSparse(model_name=SPARSE_MODEL)

    # from_documents handles:
    #   • creating the collection with both vector configs if absent
    #   • batching the upsert efficiently
    QdrantVectorStore.from_documents(
        documents=chunks,
        embedding=dense_embedder,
        sparse_embedding=sparse_embedder,
        url=QDRANT_URL,
        collection_name=collection_name,
        retrieval_mode=RetrievalMode.HYBRID,
        # Do NOT recreate the collection if it already exists (idempotent)
        force_recreate=False,
    )

    logger.info("Upsert complete for collection '%s'.", collection_name)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def ingest_csv(
    csv_path: str | Path = DEFAULT_CSV_PATH,
    collection_name: str = COLLECTION_NAME,
    force: bool = False,
) -> None:
    """
    Full ingestion pipeline: load → chunk → embed → upsert.

    Skips all steps if the target collection is already populated,
    unless *force=True* is passed.

    Parameters
    ----------
    csv_path:
        Path to the CSV file (default: ``synthetic_it_knowledge.csv``).
    collection_name:
        Qdrant collection to upsert into (default: ``it_helpdesk``).
    force:
        If ``True``, re-ingest even when the collection is non-empty.
    """
    client = QdrantClient(url=QDRANT_URL)

    # --- Guard: skip if already populated ---
    if not force and _collection_is_populated(client, collection_name):
        logger.info(
            "Skipping ingestion – collection '%s' already populated.  "
            "Pass force=True to re-ingest.",
            collection_name,
        )
        return

    # --- Pipeline ---
    documents = load_documents_from_csv(csv_path)
    chunks = chunk_documents(documents)
    upsert_to_qdrant(chunks, collection_name=collection_name)

    # --- Final count confirmation ---
    info = client.get_collection(collection_name)
    logger.info(
        "Ingestion finished.  Collection '%s' now has %d indexed point(s).",
        collection_name,
        info.points_count,
    )


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%H:%M:%S",
    )

    from dotenv import load_dotenv
    load_dotenv()

    # Collect positional args (anything not starting with --) for the csv path
    positional = [a for a in sys.argv[1:] if not a.startswith("--")]
    csv_arg = positional[0] if positional else DEFAULT_CSV_PATH
    force_arg = "--force" in sys.argv

    logger.info(
        "Starting ingestion | csv='%s' | collection='%s' | force=%s",
        csv_arg,
        COLLECTION_NAME,
        force_arg,
    )
    ingest_csv(csv_path=csv_arg, force=force_arg)
