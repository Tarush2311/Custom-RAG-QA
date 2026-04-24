# Adaptive RAG Evaluation Engine — IT Helpdesk

An intelligent Retrieval-Augmented Generation (RAG) system with adaptive query routing, multi-strategy document retrieval, and LLM-as-a-judge evaluation for IT helpdesk support. Built with **LangGraph**, **Qdrant**, and **OpenAI**.

---

## 🎯 Overview

This project implements a **stateful, adaptive RAG pipeline** that:

1. **Routes queries** into three categories: Simple, Technical, or Ambiguous
2. **Retrieves documents** using strategy-specific methods (dense/sparse/hybrid search)
3. **Generates answers** via standard RAG with retrieved context
4. **Evaluates faithfulness** using an LLM-as-a-judge scorer
5. **Self-corrects** with automatic query rewriting and retry loops (max 3 retries)

The pipeline is exposed via:
- **CLI**: `main.py` — for batch testing and evaluation
- **Web UI**: `app.py` — Streamlit interactive chat interface with conversation history

---

## 🏗️ Architecture

```
                    START
                      │
                      ▼
                   [ROUTER]           ← Classify query type
                      │
                      ▼
                [RETRIEVAL]           ← Adaptive strategy (dense/sparse/hybrid)
                      │
                      ▼
                 [GENERATOR]          ← Generate answer from context
                      │
                      ▼
                 [EVALUATOR]          ← LLM-as-a-judge faithfulness score
                      │
         ╔════════════╩════════════╗
         │                         │
    score ≥ 0.7 OR             score < 0.7 AND
    retries ≥ 3                 retries < 3
         │                         │
         ▼                         ▼
        END                 [SELF_CORRECTION]
                                   │
                                   └──→ [RETRIEVAL] (retry loop)
```

### Graph Nodes

| Node | Responsibility |
|------|---|
| **router** | Classifies query into `Simple`, `Technical`, or `Ambiguous` |
| **retrieval** | Fetches k documents using strategy selected by router |
| **generator** | Generates answer using LLM + retrieved context |
| **evaluator** | Scores faithfulness of answer w.r.t. retrieved docs (0.0–1.0) |
| **self_correction** | Rewrites query and signals retry if score is too low |

### Retrieval Strategies

- **Dense**: Pure semantic search (OpenAI `text-embedding-3-small`)
- **Sparse**: Keyword/BM25 search (FastEmbed + Qdrant BM25)
- **Hybrid**: Reciprocal Rank Fusion (dense + sparse combined)

---

## 🚀 Quick Start

### Prerequisites

- **Python 3.10+**
- **Qdrant** running locally (see below)
- **OpenAI API Key** (in `.env` or environment variable)

### 1. Install Qdrant (Docker)

```bash
docker run -p 6333:6333 qdrant/qdrant
```

Qdrant will be available at `http://localhost:6333`.

### 2. Set Up Environment

```bash
# Clone or navigate to the project directory
cd RAG_QA

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Create .env file with your API key
echo "OPENAI_API_KEY=sk-..." > .env
```

### 3. Prepare Data

Ensure `synthetic_knowledge_items.csv` is in the project root. The CSV should have columns:
- `ki_topic`: Topic of the knowledge item
- `ki_text`: Main content (used for retrieval)
- `alt_ki_text`: Alternative phrasing
- `bad_ki_text`: Intentionally incorrect variant

### 4. Run CLI (Main Entry Point)

```bash
python main.py
```

This will:
1. Auto-ingest the CSV into Qdrant (skipped if collection exists)
2. Initialize three retrieval strategies
3. Run sample IT helpdesk queries and print results

**Output**: Structured summary with router category, retry count, faithfulness score, and final answer.

### 5. Run Interactive Web UI

```bash
streamlit run app.py
```

Navigate to `http://localhost:8501` in your browser.

---

## 📁 File Structure

| File | Purpose |
|------|---------|
| **main.py** | CLI entry point; runs ingestion + sample queries |
| **app.py** | Streamlit web UI with chat history and tracing |
| **graph.py** | Defines LangGraph StateGraph and routing logic |
| **nodes.py** | All five graph node implementations |
| **state.py** | `RAGState` TypedDict (shared state schema) |
| **ingest.py** | CSV loader → chunker → Qdrant upserter |
| **vector_store.py** | Qdrant client setup; returns 3 VectorStore views |
| **requirements.txt** | Python dependencies |
| **synthetic_knowledge_items.csv** | IT knowledge base (sample data) |
| **conversations.jsonl** | Persisted chat history (created by app.py) |
| **Example_output_log.txt** | Sample CLI execution output |

---

## 📋 Dependencies

- **LangChain**: Core RAG framework (`langchain`, `langchain-openai`, `langchain-qdrant`)
- **LangGraph**: State machine & graph execution
- **Qdrant**: Vector database client
- **FastEmbed**: Sparse embedding (BM25) support
- **Pydantic v2**: Structured LLM outputs
- **OpenAI**: LLM + embeddings API
- **Streamlit**: Web UI framework
- **python-dotenv**: Environment variable management

See [requirements.txt](requirements.txt) for full list and versions.

---

## 🔧 Configuration

Key parameters (editable in code):

| Parameter | Location | Default | Description |
|-----------|----------|---------|-------------|
| `FAITHFULNESS_THRESHOLD` | `graph.py` | `0.7` | Minimum score to accept answer |
| `MAX_RETRIES` | `graph.py` | `3` | Max self-correction loops |
| `CHUNK_SIZE` | `ingest.py` | `500` | Document chunk size (chars) |
| `CHUNK_OVERLAP` | `ingest.py` | `50` | Chunk overlap (chars) |
| `COLLECTION_NAME` | `ingest.py` | `it_helpdesk` | Qdrant collection name |
| `QDRANT_URL` | `vector_store.py` | `http://localhost:6333` | Qdrant endpoint |

---

## 💡 How It Works

### Execution Flow (CLI / Main)

1. **Load Environment**: Read `OPENAI_API_KEY` from `.env`
2. **Ingest**: Load `synthetic_knowledge_items.csv`, chunk, and upsert to Qdrant
3. **Setup**: Initialize LLM, embeddings, and three vector store views
4. **Build Graph**: Compile LangGraph state machine
5. **Query**: Run sample queries through the pipeline
6. **Output**: Print category, retry count, faithfulness, and answer

### Query Processing

Each query flows through:

1. **Router**: Determines strategy (Simple → dense, Technical → sparse, Ambiguous → hybrid)
2. **Retrieval**: Fetches top-k documents per strategy
3. **Generation**: LLM produces answer using documents
4. **Evaluation**: LLM judges faithfulness of answer vs. docs
   - If score ≥ 0.7 → **End** (answer accepted)
   - If score < 0.7 AND retries < 3 → **Self-correct** (rewrite query, retry)
   - If retries ≥ 3 → **End** (cap reached, return best attempt)

---

## 🖥️ Web UI (Streamlit)

### Features

- **Chat Interface**: Real-time message input and streaming responses
- **Message History**: Displays all messages in current session
- **Pipeline Trace**: For each message, shows:
  - Router category decision
  - Retrieved documents
  - Faithfulness score
  - Retry count
  - Filtered node logs
- **Live Stats**: Sidebar statistics
  - Category breakdown (pie chart)
  - Average faithfulness score
- **Conversation History**: Searchable archive of all past conversations (stored in `conversations.jsonl`)

### Dark Theme

The UI uses a clean dark-accent theme matching GitHub's visual style.

---

## 🧪 Testing & Evaluation

### Run Sample Queries (CLI)

```bash
python main.py
```

Output example:
```
════════════════════════════════════════════════════════════════════════════
  ADAPTIVE RAG EVALUATION ENGINE — IT Helpdesk
════════════════════════════════════════════════════════════════════════════

Query 1: "How do I reset my password?"
  Category: Simple
  Documents Retrieved: 3
  Faithfulness Score: 0.92
  Retries: 0
  Answer: To reset your password, go to the login page and click "Forgot Password"...

Query 2: "Configure LDAP authentication on the mail server"
  Category: Technical
  Documents Retrieved: 2
  Faithfulness Score: 0.85
  Retries: 1
  Answer: LDAP configuration requires modifying /etc/mail/ldap.conf...
```

### Conversation Persistence

All conversations are automatically saved to `conversations.jsonl`:
```json
{
  "timestamp": "2024-01-15T10:30:45.123456",
  "question": "How do I reset my password?",
  "category": "Simple",
  "answer": "...",
  "faithfulness_score": 0.92,
  "retries": 0,
  "documents": [...]
}
```

---

## 🐛 Troubleshooting

### "Connection refused" when starting

**Cause**: Qdrant not running.  
**Solution**:
```bash
docker run -p 6333:6333 qdrant/qdrant
```

### "OPENAI_API_KEY not set"

**Cause**: Environment variable missing.  
**Solution**:
```bash
# Create .env file
echo "OPENAI_API_KEY=sk-..." > .env

# Or export in shell
export OPENAI_API_KEY=sk-...
```

### "CSV file not found"

**Cause**: `synthetic_knowledge_items.csv` not in project root.  
**Solution**: Place the CSV file in the project directory or specify path in `ingest.py`.

### Streamlit app not responding

**Cause**: Long-running query or missing Qdrant.  
**Solution**: Check Qdrant is running; increase timeout or check logs in terminal.

---

## 📊 Performance Notes

- **Ingestion**: ~2 min for 1K documents (depends on CSV size)
- **Query Latency**: 3–8s per query (depends on LLM response time + evals)
- **Storage**: ~50 MB for 1K documents in Qdrant

---

## 🔐 Security

- **API Keys**: Store `OPENAI_API_KEY` in `.env` (not in code)
- **Qdrant**: By default, runs on `localhost:6333` (local only)
- **Conversations**: Stored locally in `conversations.jsonl`

For production:
- Use Qdrant with authentication
- Deploy OpenAI calls behind a secure API gateway
- Encrypt stored conversation files

---

## 🎓 Key Concepts

### Adaptive Retrieval

Different query types benefit from different retrieval methods:
- **Simple** (conceptual): Dense semantic search captures broad meaning
- **Technical** (specific): Sparse/BM25 search preserves exact keywords and error codes
- **Ambiguous**: Hybrid search expands coverage via multi-query expansion

### LLM-as-a-Judge

Faithfulness scoring uses an LLM to evaluate whether claims in the answer are grounded in retrieved docs. Scores < 0.7 trigger self-correction.

### Self-Correction Loop

Queries can be rewritten (e.g., "What's the SSH command?" → "How do I use SSH for remote login?") and retried up to 3 times to improve answer quality.

---

## 📚 References

- [LangChain Documentation](https://python.langchain.com/)
- [LangGraph Guide](https://python.langchain.com/docs/langgraph)
- [Qdrant Vector Database](https://qdrant.tech/)
- [Streamlit Docs](https://docs.streamlit.io/)

---

## 📝 License

[Specify license if applicable]

---

## ✨ Future Enhancements

- [ ] Multi-turn conversation context (preserve prior messages in state)
- [ ] Query expansion strategies beyond ambiguous classification
- [ ] Integration with more LLM providers (Claude, Llama, etc.)
- [ ] Fine-tuned faithfulness scoring
- [ ] Export conversation reports (PDF, markdown)
- [ ] A/B testing framework for retrieval strategies
- [ ] Real-time analytics dashboard

---

**Built using LangChain, LangGraph, and Qdrant.**
