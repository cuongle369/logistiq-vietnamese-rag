# LogistiQ: Vietnamese Logistics RAG Assistant

**SEAL Hackathon Spring 2026, Domain-Specific RAG. 2nd Prize (top 2 of 40 teams).**

A Vietnamese-language assistant for logistics sales staff. It answers questions about orders (structured data in PostgreSQL), company policies, and past customer conversations (unstructured documents in Qdrant). The source data mixes CSV order exports, DOCX and PDF policies, PDF chat logs, and scanned price-list and invoice images.

## Architecture

```
                     ┌──────────────────────── Ingestion ────────────────────────┐
CSV orders ─────────►│ pandas, type coercion ───────────► PostgreSQL  (orders)    │
DOCX / PDF policies ►│ Docling → Markdown → chunks → bge-m3 → Qdrant (policies)   │
PDF chat logs ──────►│ Docling → Markdown → chunks → bge-m3 → Qdrant (conversations)
Price-list / invoice │ Gemini Vision → structured JSON → text → bge-m3            │
images ─────────────►│                                       → Qdrant (images)    │
                     └────────────────────────────────────────────────────────────┘

Question (Vietnamese)
   │
   ├─► LLM query router ── "sql" | "rag" | "both"   (keyword fallback if the LLM answer is invalid)
   │
   └─► ReAct agent (Gemini, 5-turn memory) with three tools:
         query_orders_database   text-to-SQL on PostgreSQL (SELECT-only, row limit)
         search_policies         vector search over policies
         search_conversations    vector search over chat logs
```

## Highlights

- **Query routing.** An LLM classifies each question as `sql` (order lookups, revenue, counts), `rag` (policies, procedures, conversation history) or `both` (for example, "is VIP customer KH00021 eligible for a fee discount?"). A keyword heuristic takes over when the LLM answer is not one of the three labels.
- **Text-to-SQL with guardrails.** The LLM receives the table schema and sample rows and writes PostgreSQL. Before execution, [`database/sql_guard.py`](database/sql_guard.py) rejects anything but a single `SELECT` / `WITH` statement, and the query runs in a `READ ONLY` transaction with a row limit. Unit tests are in [`tests/test_sql_guard.py`](tests/test_sql_guard.py).
- **Multimodal ingestion.** Docling converts DOCX and PDF to Markdown, which keeps tables readable before chunking. Images are classified by file name (price list, invoice, customer-tier benefits), and Gemini Vision extracts each type into its own JSON schema. Calls are rate-limited, and the image step can resume from a given index.
- **Local embeddings.** `BAAI/bge-m3` (multilingual, handles Vietnamese) runs on GPU when available.
- **Idempotent loads.** Order rows are upserted on `order_code`, so ingestion can be re-run safely.

## Run

```bash
docker compose up -d                 # PostgreSQL 16 + Qdrant
pip install -r requirements.txt      # install a CUDA build of torch separately for GPU embeddings
cp .env.example .env                 # set GOOGLE_API_KEY and the data paths

python main.py ingest --all          # or --csv / --policy / --conv / --images
python main.py status                # check services and collection sizes
python main.py chat                  # interactive chat (--verbose shows the agent's steps)

python -m unittest discover -s tests -t .
```

The hackathon dataset belongs to the organizers and is not included. By default the data paths in `.env.example` point to `data/`: daily order CSVs, policy DOCX/PDF, conversation PDFs, a complaints DOCX, and the price-list / invoice images.

## Layout

```
main.py                 CLI: ingest, chat, status
config.py               settings loaded from .env
ingestion/              csv_ingestor, docling_ingestor, image_ingestor (Gemini Vision)
database/               PostgresManager, sql_guard
retrieval/              router, sql_retriever (text-to-SQL), rag_retriever (Qdrant)
agent/                  LangChain ReAct agent with the three tools
docker-compose.yml      PostgreSQL + Qdrant
```

## Tech stack

Python, LangChain, Gemini (`gemini-2.0-flash`, text and vision), Docling, bge-m3 (sentence-transformers), Qdrant, PostgreSQL, SQLAlchemy, Docker Compose.
