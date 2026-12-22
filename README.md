# RAG Backend (Document Ingestion + Conversational RAG)

A FastAPI backend built with two REST APIs:

1. **Document Ingestion API** - upload `.pdf` or `.txt` files, extract text, split using one of two selectable chunking strategies (`fixed` or `sentence`), generate embeddings with FastEmbed, store vectors in Qdrant, and save file metadata in SQLite.
2. **Conversational RAG API** - custom RAG pipeline (no LangChain / `RetrievalQAChain`) with Redis-backed multi-turn chat memory, query rewriting for follow-up questions, and LLM-driven interview booking (name, email, date, time) saved in SQLite.

## Stack

- **API:** FastAPI, Pydantic v2, Uvicorn
- **Vector DB:** Qdrant (local on-disk mode by default, or Docker via `QDRANT_URL`)
- **Embeddings:** FastEmbed (`BAAI/bge-small-en-v1.5`, runs locally on CPU)
- **LLM:** Groq (`openai/gpt-oss-120b`) via the OpenAI-compatible SDK (also works with OpenAI or Ollama)
- **Chat Memory:** Redis
- **Metadata & Bookings DB:** SQLite via SQLAlchemy 2.0 (swap to PostgreSQL by changing `DATABASE_URL`)
- **PDF Parsing:** `pypdf`

## How it works

### 1. Document ingestion

```text
Upload (.pdf / .txt) -> extract text -> chunk (fixed or sentence)
  -> embed chunks (FastEmbed) -> store vectors + text in Qdrant
                              -> store document metadata in SQLite
```

Two chunking strategies are implemented in `app/services/chunking.py`:
- `fixed`: splits text into character windows of `chunk_size` with `chunk_overlap`, breaking at spaces so words are not cut in half.
- `sentence`: splits on sentence boundaries and groups whole sentences up to `chunk_size`, repeating trailing sentences for overlap.

### 2. Conversational RAG and interview booking

```text
User message + session_id
  -> load recent chat history and any booking draft from Redis
  -> single LLM call (JSON mode) to classify intent ("question" vs "booking"),
     extract any booking fields, and rewrite follow-ups into a standalone query
  -> if question: embed standalone query -> search Qdrant top-k -> answer with context + history
  -> if booking: merge extracted fields into draft -> validate in Python
       - missing/invalid fields -> save draft in Redis and ask for what is missing
       - all fields valid       -> save booking in SQLite and clear draft
  -> append user + assistant messages to Redis (with TTL)
```

For bookings, the LLM extracts structured values (including converting relative dates like "tomorrow" or times like "3pm"), while Python (`app/services/booking_service.py`) validates email format, future dates, and time parsing before saving anything to SQL.

## Project structure

```text
.
├── app/
│   ├── main.py                  # FastAPI app, lifespan, error handlers
│   ├── core/
│   │   ├── config.py            # Environment-based Settings
│   │   ├── exceptions.py        # Domain exceptions -> HTTP status codes
│   │   └── logging.py
│   ├── db/
│   │   ├── database.py          # SQLAlchemy engine and session dependency
│   │   └── models.py            # Document and Booking ORM tables
│   ├── schemas/                 # Pydantic request/response models
│   ├── api/
│   │   ├── deps.py              # FastAPI dependency wiring
│   │   └── routes/
│   │       ├── documents.py     # /api/v1/documents/*
│   │       └── chat.py          # /api/v1/chat*, /api/v1/bookings
│   └── services/
│       ├── text_extraction.py   # .pdf / .txt extraction
│       ├── chunking.py          # FixedSizeChunker and SentenceChunker
│       ├── embeddings.py        # FastEmbed wrapper
│       ├── vector_store.py      # Qdrant upsert/search/delete
│       ├── document_service.py  # Ingestion orchestration
│       ├── chat_memory.py       # Redis chat history + booking draft
│       ├── llm.py               # OpenAI-compatible LLM client
│       ├── prompts.py           # Routing and RAG prompts
│       ├── booking_service.py   # Booking validation and persistence
│       └── chat_service.py      # Custom RAG + booking pipeline
├── tests/                       # Unit + API tests (no external services required)
├── sample_docs/company_handbook.txt
├── docker-compose.yml           # Redis + Qdrant
├── requirements.txt
├── requirements-dev.txt
├── .env.example
└── pyproject.toml
```

## Setup

### Requirements
- Python 3.11+
- Docker (for Redis, and optionally Qdrant)
- A Groq API key from https://console.groq.com/keys (or an OpenAI key)

### 1. Create a virtual environment and install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure environment variables

```bash
cp .env.example .env
```

Edit `.env` and add your Groq API key:

```env
LLM_API_KEY=your_groq_api_key_here
LLM_BASE_URL=https://api.groq.com/openai/v1
LLM_MODEL=openai/gpt-oss-120b
REDIS_URL=redis://localhost:6379/0
```

To use OpenAI instead, remove `LLM_BASE_URL` and set `LLM_MODEL=gpt-4o-mini`.

### 3. Start Redis

```bash
docker compose up -d
```

Qdrant runs in local on-disk mode (`./data/qdrant`) by default. To use the Docker Qdrant container instead, add `QDRANT_URL=http://localhost:6333` to `.env`.

### 4. Run the server

```bash
uvicorn app.main:app --reload
```

Interactive Swagger docs are available at http://127.0.0.1:8000/docs.

Note: the first upload downloads the local embedding model (~130 MB) once and caches it.

## API usage

Base URL: `http://127.0.0.1:8000/api/v1`

### Document ingestion

| Method | Path | Description |
|---|---|---|
| `POST` | `/documents/upload` | Upload `.pdf`/`.txt`, chunk, embed, and store |
| `GET` | `/documents` | List all uploaded documents |
| `GET` | `/documents/{document_id}` | Get metadata for one document |
| `DELETE` | `/documents/{document_id}` | Delete a document and its Qdrant vectors |

Example upload:

```bash
curl -X POST http://127.0.0.1:8000/api/v1/documents/upload \
  -F "file=@sample_docs/company_handbook.txt" \
  -F "chunking_strategy=sentence" \
  -F "chunk_size=400" \
  -F "chunk_overlap=80"
```

### Conversational RAG and bookings

| Method | Path | Description |
|---|---|---|
| `POST` | `/chat` | Ask a question about uploaded documents or book an interview |
| `GET` | `/chat/{session_id}/history` | Fetch stored conversation history from Redis |
| `DELETE` | `/chat/{session_id}` | Clear session history and any unfinished booking |
| `GET` | `/bookings` | List all saved interview bookings |

Ask a question (omit `session_id` on the first turn; the server returns one):

```bash
curl -X POST http://127.0.0.1:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Who founded Acme Robotics?"}'
```

Send a follow-up using the returned `session_id`:

```bash
curl -X POST http://127.0.0.1:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "When did she start it?", "session_id": "<session_id>"}'
```

Book an interview (works in one message or across multiple turns):

```bash
curl -X POST http://127.0.0.1:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Book an interview for Asha Rai, asha@example.com on 2026-12-25 at 3pm"}'
```

## Testing and checks

The test suite uses `fakeredis`, Qdrant in-memory mode, a temporary SQLite DB, and fake embedder/LLM clients so it runs offline with no external services:

```bash
pip install -r requirements-dev.txt
pytest
ruff check app tests
mypy app
```

## Configuration

All settings are defined in `app/core/config.py`:

| Variable | Default | Description |
|---|---|---|
| `LLM_API_KEY` | `""` | Groq or OpenAI API key |
| `LLM_BASE_URL` | `None` | `https://api.groq.com/openai/v1` for Groq; empty for OpenAI |
| `LLM_MODEL` | `gpt-4o-mini` | Model ID (`openai/gpt-oss-120b` in `.env.example` for Groq) |
| `REDIS_URL` | `redis://localhost:6379/0` | Redis connection URL |
| `CHAT_HISTORY_MAX_MESSAGES` | `20` | Max messages kept per session |
| `CHAT_HISTORY_TTL_SECONDS` | `86400` | Session expiry in seconds |
| `QDRANT_URL` | `None` | Optional Qdrant server URL (uses `./data/qdrant` if unset) |
| `QDRANT_COLLECTION` | `documents` | Qdrant collection name |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | FastEmbed model name |
| `DATABASE_URL` | `sqlite:///./data/app.db` | SQLAlchemy database URL |
| `DEFAULT_CHUNK_SIZE` | `800` | Default chunk size (characters) |
| `DEFAULT_CHUNK_OVERLAP` | `100` | Default chunk overlap (characters) |
| `RETRIEVAL_TOP_K` | `4` | Number of chunks retrieved per query |

## Troubleshooting

- **`503` Redis unavailable:** make sure Redis is running (`docker compose up -d`).
- **`502` LLM request failed:** verify `LLM_API_KEY`, `LLM_BASE_URL`, and `LLM_MODEL` in `.env`, then restart `uvicorn` (`--reload` does not reload `.env` changes).
- **`422` No text could be extracted:** scanned image-only PDFs without a text layer are not supported.
- **Port 8000 conflict:** if another service or Docker container uses `localhost:8000`, open `http://127.0.0.1:8000/docs` or run `uvicorn app.main:app --reload --port 8001`.
- **Conda + venv error (`failed to parse CPython sys.version`):** run `conda deactivate`, remove `.venv`, and recreate it with standard `python3 -m venv .venv`.
