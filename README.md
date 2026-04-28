# productivity-mcp

A production-ready personal productivity assistant built as an **MCP (Model Context Protocol) server**. It ingests everyday documents — to-do lists, meeting notes, emails, PDFs, and images — extracts actionable tasks, stores them in SQLite, enables semantic search via RAG, generates AI-powered daily plans through Claude, and delivers output to Telegram.

---

## Architecture (ASCII Diagram)

```
┌─────────────────────────────────────────────────────────────────────┐
│                         External Clients                            │
│                                                                     │
│   ┌──────────────────────────┐    ┌──────────────────────────┐     │
│   │  External MCP Client     │    │     Telegram User        │     │
│   │  (Claude / AI agent)     │    │                          │     │
│   └────────────┬─────────────┘    └────────────┬─────────────┘     │
└────────────────┼──────────────────────────────┼────────────────────┘
                 │ tool calls                    │ /commands
                 ▼                               ▼
   ┌─────────────────────────┐   ┌──────────────────────────────┐
   │      MCP Server         │   │        Telegram Bot          │
   │  (mcp Python SDK)       │   │  (python-telegram-bot v20)   │
   │                         │   │                              │
   │  • ingest_document      │   │  • /start                    │
   │  • get_daily_plan       │   │  • /plan                     │
   │  • search_tasks         │   │  • /focus                    │
   │  • send_reminder        │   │  • /review                   │
   │  • log_interaction      │   │  • /ingest <file_path>       │
   └────────────┬────────────┘   └────────────┬─────────────────┘
                │                              │
                └──────────────┬───────────────┘
                               │ validated input
                               ▼
              ┌────────────────────────────────┐
              │           Orchestrator          │
              │  (central workflow coordinator) │
              └──┬──────┬──────┬──────┬────────┘
                 │      │      │      │      │
        ┌────────┘  ┌───┘  ┌───┘  ┌───┘  └────────┐
        ▼           ▼      ▼      ▼                 ▼
  ┌──────────┐ ┌────────┐ ┌──────────┐ ┌─────────┐ ┌──────────┐
  │ Document │ │  Task  │ │Retrieval │ │ Planner │ │Delivery  │
  │  Agent   │ │ Agent  │ │  Agent   │ │  Agent  │ │  Agent   │
  └────┬─────┘ └───┬────┘ └────┬─────┘ └────┬────┘ └────┬─────┘
       │           │           │             │            │
       │      ┌────┘           │             │            │
       ▼      ▼                ▼             ▼            ▼
   ┌───────┐ ┌──────────┐ ┌────────┐ ┌──────────┐ ┌──────────┐
   │ Files │ │  SQLite  │ │ChromaDB│ │ Claude   │ │Telegram  │
   │ (disk)│ │ Database │ │(vector │ │   API    │ │ Bot API  │
   │       │ │          │ │ store) │ │          │ │          │
   └───────┘ └──────────┘ └────────┘ └──────────┘ └──────────┘

Cross-cutting concerns (applied to all layers):
  ┌─────────────────────────────────────────────────────────────┐
  │  Guardrails (Pydantic v2)  │  Observability (loguru + OTel) │
  │  Config (pydantic-settings)│                                │
  └─────────────────────────────────────────────────────────────┘
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.11+ |
| Configuration | pydantic-settings 2.3.4 |
| Data validation | pydantic 2.7.4 |
| MCP protocol | mcp 1.3.0 (Anthropic SDK) |
| LLM | anthropic 0.28.0 (claude-sonnet-4-20250514) |
| Telegram bot | python-telegram-bot 20.8 |
| PDF parsing | PyPDF2 3.0.1 |
| OCR | pytesseract 0.3.10, Pillow 10.3.0, pdf2image 1.17.0 |
| Embeddings | sentence-transformers 3.0.1 (all-MiniLM-L6-v2) |
| Vector store | chromadb 0.5.3 |
| Database | SQLite (stdlib sqlite3) |
| Logging | loguru 0.7.2 |
| Tracing | opentelemetry-api/sdk 1.25.0 |
| Testing | pytest 8.2.2, pytest-asyncio 0.23.7, pytest-mock 3.14.0 |
| Property tests | hypothesis 6.104.2 |

---

## Setup

### Prerequisites

- Python 3.11 or higher
- [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) installed on your system (required for image/scanned-PDF parsing)
- A Telegram bot token from [@BotFather](https://t.me/BotFather)
- An Anthropic API key from [console.anthropic.com](https://console.anthropic.com/)

### 1. Clone the repository

```bash
git clone <repository-url>
cd productivity-mcp
```

### 2. Create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate   # Linux / macOS
.venv\Scripts\activate      # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

```bash
cp .env.example .env
```

Open `.env` and fill in the required values:

```dotenv
# Required
ANTHROPIC_API_KEY=sk-ant-your-api-key-here
TELEGRAM_BOT_TOKEN=123456789:AABBCCDDEEFFaabbccddeeff-your-token
TELEGRAM_CHAT_ID=987654321

# Optional (defaults shown)
CHROMA_PERSIST_DIR=./chroma_data
DB_PATH=./productivity.db
LOG_PATH=./logs/app.log
DEFAULT_MODE=plan
```

To find your `TELEGRAM_CHAT_ID`, send a message to your bot and then call:
```
https://api.telegram.org/bot<TOKEN>/getUpdates
```
Look for `"chat" -> "id"` in the response.

### 5. Initialize the database

```bash
python -m db.init_db
```

### 6. Run the MCP server

```bash
python -m mcp_server
```

The server communicates over stdio and is ready to accept tool calls from any MCP-compatible client (e.g., Claude Desktop).

### 7. Run the Telegram bot (optional, separate process)

```bash
python -m telegram_bot.bot
```

---

## Usage

### Telegram Commands

| Command | Description |
|---|---|
| `/start` | Show the welcome message and list all available commands |
| `/plan` | Generate a full daily plan covering all pending tasks |
| `/focus` | Generate a focused plan limited to the 3 highest-priority tasks |
| `/review` | Generate a plan with a summary of completed tasks |
| `/ingest <file_path>` | Ingest a document and extract tasks from it |

**Examples:**

```
/start
/plan
/focus
/review
/ingest /home/user/documents/todo.txt
/ingest /home/user/documents/meeting_notes.pdf
```

### MCP Tools

The MCP server exposes five tools callable by any MCP-compatible client:

#### `ingest_document`

Parses a document file and extracts tasks into the database.

```json
{
  "file_path": "/path/to/todo.txt",
  "file_type": ".txt"
}
```

Supported `file_type` values: `.txt`, `.md`, `.pdf`, `.png`, `.jpg`, `.jpeg`

Response:
```json
{
  "task_count": 5,
  "file_path": "/path/to/todo.txt"
}
```

#### `get_daily_plan`

Generates an AI-powered daily plan based on pending tasks.

```json
{
  "mode": "plan"
}
```

Valid `mode` values: `focus`, `plan`, `review`

Response:
```json
{
  "tasks": ["Review pull requests", "Write unit tests", "Update documentation"],
  "reminders": ["Stand-up at 10am", "1:1 with manager at 3pm"],
  "tips": ["Take a 5-minute break every hour to maintain focus."]
}
```

#### `search_tasks`

Searches tasks using a natural language query (semantic search via RAG).

```json
{
  "query": "tasks related to testing",
  "top_k": 5
}
```

Response:
```json
{
  "results": [
    {
      "task_id": "550e8400-e29b-41d4-a716-446655440000",
      "description": "Write unit tests for the auth module",
      "score": 0.92
    }
  ]
}
```

#### `send_reminder`

Sends a Telegram reminder for a specific task.

```json
{
  "task_id": "550e8400-e29b-41d4-a716-446655440000",
  "message": "This is due today!"
}
```

Response:
```json
{
  "success": true,
  "message_id": 42,
  "chat_id": "987654321"
}
```

#### `log_interaction`

Logs a user interaction to the database.

```json
{
  "user_id": "alice",
  "action": "opened the daily plan"
}
```

Response:
```json
{
  "status": "logged"
}
```

---

## RAG and Multi-Agent Concepts

### Retrieval-Augmented Generation (RAG)

RAG is a technique that enhances LLM responses by first retrieving relevant context from a knowledge base before generating a response. In this system:

1. **Ingestion**: When a document is ingested, each task description is converted into a 384-dimensional vector embedding using the `all-MiniLM-L6-v2` sentence-transformer model.
2. **Storage**: These embeddings are stored in ChromaDB, a persistent embedded vector database, alongside the task text and metadata.
3. **Retrieval**: When a user searches for tasks or the planner needs context, the query is embedded using the same model and ChromaDB performs a cosine similarity search to find the most semantically relevant tasks.
4. **Generation**: The retrieved tasks are included in the prompt sent to Claude, giving the LLM grounded, up-to-date context rather than relying solely on its training data.

This means you can search for "tasks about the quarterly report" and find tasks phrased as "prepare Q3 slides" — because the embeddings capture semantic meaning, not just keyword matches.

### Multi-Agent Architecture

The system uses a **multi-agent architecture** where a central Orchestrator delegates work to five specialized sub-agents, each with a single responsibility:

| Agent | Responsibility |
|---|---|
| **Document Agent** | Parses files (text, PDF, images with OCR) and extracts raw text |
| **Task Agent** | All SQLite CRUD operations — insert, update, retrieve, delete tasks and interactions |
| **Retrieval Agent** | Manages ChromaDB — embeds task descriptions and performs semantic search |
| **Planner Agent** | Calls the Claude API to generate structured daily plans with retry logic |
| **Delivery Agent** | Formats messages and sends them via the Telegram Bot API |

The **Orchestrator** composes these agents into higher-level workflows:
- `ingest_document`: Document Agent → Task Agent → Retrieval Agent
- `get_daily_plan`: Task Agent → Planner Agent → (log interaction)
- `search_tasks`: Retrieval Agent → (log interaction)
- `send_reminder`: Task Agent → Delivery Agent → (log interaction)

This decomposition makes each agent independently testable, replaceable, and extensible without touching the others.

---

## Running the Test Suite

### Run all tests

```bash
pytest
```

### Run with verbose output

```bash
pytest -v
```

### Run a specific test file

```bash
pytest tests/test_task_agent.py -v
pytest tests/test_guardrails.py -v
pytest tests/test_retrieval_agent.py -v
```

### Run only property-based tests

```bash
pytest -k "hypothesis or property" -v
```

### Run with coverage report

```bash
pip install pytest-cov
pytest --cov=. --cov-report=term-missing
```

### Test structure

```
tests/
├── conftest.py              # shared fixtures: in-memory SQLite, temp ChromaDB dir, mock agents
├── test_document_agent.py   # .txt, .pdf, image parsing; error cases
├── test_task_agent.py       # insert, update, retrieve, delete, interactions + Property 7
├── test_retrieval_agent.py  # embed/search round-trip + Property 4
├── test_planner_agent.py    # plan generation, schema validation, retry logic + Property 5
├── test_delivery_agent.py   # formatting, message splitting + Property 6
├── test_guardrails.py       # input/output validation + Properties 1, 2, 3
├── test_orchestrator.py     # integration tests for full workflow paths
└── test_mcp_server.py       # MCP tool handler unit tests
```

### Property-based tests (Hypothesis)

The suite includes seven property-based tests that verify universal invariants across randomly generated inputs:

| Property | Description | File |
|---|---|---|
| 1 | Guardrails reject strings > 10,000 chars | `test_guardrails.py` |
| 2 | Guardrails reject strings with blocked keywords | `test_guardrails.py` |
| 3 | Guardrails reject whitespace-only strings | `test_guardrails.py` |
| 4 | Embedding → store → retrieve returns original task as top result | `test_retrieval_agent.py` |
| 5 | Valid `DailyPlanOutput` always has non-empty tasks, reminders, and tips | `test_planner_agent.py` |
| 6 | `_split_message` always produces segments ≤ 4,096 characters | `test_delivery_agent.py` |
| 7 | Inserting a task increases task count by exactly one | `test_task_agent.py` |

---

## Project Structure

```
productivity-mcp/
├── agents/
│   ├── document_agent.py    # file parsing and OCR
│   ├── task_agent.py        # SQLite CRUD
│   ├── retrieval_agent.py   # ChromaDB vector operations
│   ├── planner_agent.py     # Claude API integration
│   ├── delivery_agent.py    # Telegram message delivery
│   └── orchestrator.py      # central workflow coordinator
├── mcp_server/
│   ├── server.py            # MCP tool registration and dispatch
│   └── __main__.py          # entry point
├── telegram_bot/
│   └── bot.py               # command handlers
├── rag/
│   └── embedder.py          # sentence-transformers wrapper
├── db/
│   ├── schema.sql           # SQLite table definitions
│   └── init_db.py           # database initializer
├── guardrails/
│   └── models.py            # Pydantic input/output models
├── observability/
│   └── logger.py            # loguru + OpenTelemetry setup
├── tests/                   # pytest test suite
├── sample_docs/             # sample documents for demo
│   ├── sample_todo.txt
│   ├── sample_meeting_notes.txt
│   └── sample_email.txt
├── logs/                    # log output directory
├── config.py                # pydantic-settings configuration
├── requirements.txt         # pinned dependencies
└── .env.example             # environment variable template
```

---

## Sample Documents

The `sample_docs/` directory contains three realistic documents for testing the ingestion workflow:

- `sample_todo.txt` — a personal to-do list with actionable items
- `sample_meeting_notes.txt` — meeting notes with action items and follow-ups
- `sample_email.txt` — an email thread with tasks embedded in the body

Ingest them via the MCP tool or Telegram:
```
/ingest sample_docs/sample_todo.txt
/ingest sample_docs/sample_meeting_notes.txt
/ingest sample_docs/sample_email.txt
```

---

## Environment Variables Reference

| Variable | Required | Default | Description |
|---|---|---|---|
| `ANTHROPIC_API_KEY` | ✅ | — | Anthropic API key for Claude |
| `TELEGRAM_BOT_TOKEN` | ✅ | — | Telegram bot token from @BotFather |
| `TELEGRAM_CHAT_ID` | ✅ | — | Telegram chat ID for message delivery |
| `CHROMA_PERSIST_DIR` | ❌ | `./chroma_data` | Directory for ChromaDB vector store |
| `DB_PATH` | ❌ | `./productivity.db` | SQLite database file path |
| `LOG_PATH` | ❌ | `./logs/app.log` | Structured JSON log output path |
| `DEFAULT_MODE` | ❌ | `plan` | Default working mode (`focus`/`plan`/`review`) |

---

## Web Interface

A full-stack web UI built with **FastAPI** (backend) and **React + Tailwind CSS** (frontend) sits on top of the existing agent layer without modifying any agent code.

### Features

- **Dashboard** — metric cards, mode selector, one-click plan generation
- **Tasks** — filterable table with inline status updates and delete
- **Ingest** — drag-and-drop document upload (.txt, .pdf, .md)
- **Search** — semantic search with similarity score bars
- **Activity Log** — recent interaction history

### Running the web interface

**1. Install backend dependencies**

```bash
pip install fastapi uvicorn python-multipart
```

Or install everything at once:

```bash
pip install -r requirements.txt
```

**2. Start the FastAPI backend**

```bash
uvicorn api.main:app --reload --port 8000
```

The API will be available at http://localhost:8000  
Interactive docs: http://localhost:8000/docs

**3. Install and start the React frontend**

```bash
cd frontend
npm install
npm run dev
```

The UI will be available at http://localhost:5173

> The Vite dev server proxies all `/api` requests to `http://localhost:8000` automatically.

### API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/api/health` | Check SQLite and ChromaDB connectivity |
| POST | `/api/ingest` | Upload and ingest a document |
| GET | `/api/tasks` | List tasks (optional `?status=` filter) |
| PATCH | `/api/tasks/{id}/status` | Update task status |
| DELETE | `/api/tasks/{id}` | Delete a task |
| POST | `/api/plan` | Generate a daily plan |
| GET | `/api/search` | Semantic search (`?q=query`) |
| GET | `/api/interactions` | Recent activity log |
