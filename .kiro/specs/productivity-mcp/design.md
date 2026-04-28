# Design Document

## Overview

The `productivity-mcp` system is a production-ready Python application that acts as a personal productivity assistant. It ingests everyday documents (to-do lists, meeting notes, emails, PDFs, images), extracts actionable tasks, stores them in a SQLite database, enables semantic search via RAG, generates AI-powered daily plans through Claude, and delivers output via a Telegram bot.

The system is exposed as an MCP (Model Context Protocol) server using Anthropic's official Python SDK, allowing external AI clients to invoke productivity workflows programmatically. Internally it uses a multi-agent architecture where a central Orchestrator delegates work to specialized sub-agents.

**Key design decisions:**

- **MCP as the external interface**: The official `mcp` Python SDK provides the tool-exposure layer, keeping the internal architecture decoupled from the protocol.
- **Multi-agent decomposition**: Each concern (document parsing, task CRUD, retrieval, planning, delivery) is isolated in its own agent class, making the system testable and extensible.
- **SQLite for persistence**: Lightweight, zero-infrastructure, file-based — appropriate for a personal productivity tool.
- **ChromaDB for vector storage**: Persistent, embedded vector store that pairs naturally with `sentence-transformers` without requiring a separate service.
- **Pydantic for guardrails**: All inputs and outputs are validated through Pydantic models before any agent processes them.
- **Async-first**: The Telegram bot and MCP server both operate asynchronously using `asyncio`; agents expose both sync and async interfaces as needed.

---

## Architecture

```mermaid
graph TD
    subgraph External
        Client["External MCP Client / Claude"]
        TG["Telegram User"]
    end

    subgraph MCP Layer
        MCP_Server["MCP Server\n(mcp Python SDK)"]
    end

    subgraph Bot Layer
        TelegramBot["Telegram Bot\n(python-telegram-bot v20)"]
    end

    subgraph Core
        Orchestrator["Orchestrator"]
        DocAgent["Document_Agent"]
        TaskAgent["Task_Agent"]
        RetrievalAgent["Retrieval_Agent"]
        PlannerAgent["Planner_Agent"]
        DeliveryAgent["Delivery_Agent"]
    end

    subgraph Infrastructure
        SQLite["SQLite Database\n(tasks / interactions / documents)"]
        ChromaDB["ChromaDB\n(vector store)"]
        ClaudeAPI["Claude API\n(claude-sonnet-4-20250514)"]
        TelegramAPI["Telegram Bot API"]
    end

    subgraph Cross-Cutting
        Guardrails["Guardrails\n(Pydantic models)"]
        Observability["Observability Layer\n(loguru + OpenTelemetry)"]
        Config["Config\n(environment variables)"]
    end

    Client -->|tool calls| MCP_Server
    TG -->|commands| TelegramBot
    MCP_Server -->|validated input| Orchestrator
    TelegramBot -->|workflow calls| Orchestrator
    Orchestrator --> DocAgent
    Orchestrator --> TaskAgent
    Orchestrator --> RetrievalAgent
    Orchestrator --> PlannerAgent
    Orchestrator --> DeliveryAgent
    DocAgent --> TaskAgent
    TaskAgent --> SQLite
    TaskAgent --> RetrievalAgent
    RetrievalAgent --> ChromaDB
    PlannerAgent --> ClaudeAPI
    DeliveryAgent --> TelegramAPI
    Guardrails -.->|validates| MCP_Server
    Guardrails -.->|validates| PlannerAgent
    Guardrails -.->|validates| DeliveryAgent
    Observability -.->|instruments| Orchestrator
    Observability -.->|instruments| DocAgent
    Observability -.->|instruments| TaskAgent
    Observability -.->|instruments| RetrievalAgent
    Observability -.->|instruments| PlannerAgent
    Observability -.->|instruments| DeliveryAgent
    Config -.->|configures| MCP_Server
    Config -.->|configures| TelegramBot
```

**Request flow for `get_daily_plan`:**

```
MCP Client
  → MCP_Server (validates input via Guardrails)
  → Orchestrator.get_daily_plan(mode)
  → TaskAgent.get_tasks(status="pending")
  → PlannerAgent.generate_plan(mode, tasks)
    → Claude API
    → Guardrails.validate_output(DailyPlanOutput)
  → Orchestrator logs Interaction
  → returns Daily_Plan JSON
```

---

## Components and Interfaces

### MCP Server (`mcp_server/server.py`)

Wraps the Anthropic `mcp` Python SDK. Registers five tools and delegates to the Orchestrator after Guardrails validation.

```python
from mcp.server import Server
from mcp.server.stdio import stdio_server

app = Server("productivity-mcp")

@app.tool()
async def ingest_document(file_path: str, file_type: str) -> dict: ...

@app.tool()
async def get_daily_plan(mode: str) -> dict: ...

@app.tool()
async def search_tasks(query: str, top_k: int = 5) -> dict: ...

@app.tool()
async def send_reminder(task_id: str, message: str) -> dict: ...

@app.tool()
async def log_interaction(user_id: str, action: str) -> dict: ...
```

Each tool handler:
1. Instantiates the appropriate Pydantic input model (raises `ValidationError` on failure)
2. Calls `Orchestrator.<method>()`
3. Logs the interaction via `Task_Agent.log_interaction()`
4. Returns a structured dict

### Orchestrator (`agents/orchestrator.py`)

Central coordinator. Holds references to all sub-agents and exposes high-level workflow methods.

```python
class Orchestrator:
    def __init__(self, doc_agent, task_agent, retrieval_agent,
                 planner_agent, delivery_agent): ...

    async def ingest_document(self, file_path: str, file_type: str) -> IngestResult: ...
    async def get_daily_plan(self, mode: WorkingMode) -> DailyPlanOutput: ...
    async def search_tasks(self, query: str, top_k: int) -> SearchResult: ...
    async def send_reminder(self, task_id: str, message: str) -> DeliveryResult: ...
    def log_interaction(self, user_id: str, action: str) -> InteractionRecord: ...
```

### Document Agent (`agents/document_agent.py`)

Handles file reading and OCR. Returns raw extracted text or a structured error.

```python
class DocumentAgent:
    def parse(self, file_path: str, file_type: str) -> ParseResult: ...
    def _parse_text(self, path: Path) -> str: ...
    def _parse_pdf(self, path: Path) -> str: ...
    def _parse_image(self, path: Path) -> str: ...
```

Parsing strategy:
- `.txt` / `.md` → `Path.read_text(encoding="utf-8")`
- `.pdf` → `pypdf2.PdfReader`; if any page yields < 10 chars, fall back to `pytesseract` on that page via `pdf2image` + `Pillow`
- `.png` / `.jpg` / `.jpeg` → `pytesseract.image_to_string(PIL.Image.open(path))`

### Task Agent (`agents/task_agent.py`)

All SQLite CRUD operations. Uses `sqlite3` from the standard library with parameterized queries.

```python
class TaskAgent:
    def insert_task(self, description: str) -> Task: ...
    def update_task_status(self, task_id: str, status: TaskStatus) -> Task: ...
    def get_tasks(self, status: TaskStatus | None = None) -> list[Task]: ...
    def delete_task(self, task_id: str) -> bool: ...
    def log_interaction(self, record: InteractionRecord) -> None: ...
    def get_interactions(self, limit: int = 50) -> list[InteractionRecord]: ...
    def log_document(self, record: DocumentRecord) -> None: ...
```

### Retrieval Agent (`agents/retrieval_agent.py`)

Manages the ChromaDB collection and the sentence-transformer embedder.

```python
class RetrievalAgent:
    def __init__(self, persist_dir: str): ...
    def embed_and_upsert(self, task_id: str, description: str) -> None: ...
    def search(self, query: str, top_k: int = 5) -> list[SearchHit]: ...
    def delete(self, task_id: str) -> None: ...
```

The embedder is initialized once at startup:
```python
from sentence_transformers import SentenceTransformer
model = SentenceTransformer("all-MiniLM-L6-v2")
```

ChromaDB is initialized with `chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)`.

### Planner Agent (`agents/planner_agent.py`)

Calls the Claude API and validates the response.

```python
class PlannerAgent:
    async def generate_plan(
        self, mode: WorkingMode, tasks: list[Task]
    ) -> DailyPlanOutput: ...
    def _build_prompt(self, mode: WorkingMode, tasks: list[Task]) -> str: ...
```

Retry logic: up to 3 total attempts (1 initial + 2 retries) on `OutputValidationError`.

### Delivery Agent (`agents/delivery_agent.py`)

Formats and sends Telegram messages. Uses `python-telegram-bot` v20 async API.

```python
class DeliveryAgent:
    async def send_message(self, text: str, chat_id: str) -> DeliveryResult: ...
    def format_daily_plan(self, plan: DailyPlanOutput) -> str: ...
    def _split_message(self, text: str, limit: int = 4096) -> list[str]: ...
```

### Telegram Bot (`telegram_bot/bot.py`)

Registers command handlers and bridges to the Orchestrator.

```python
async def cmd_start(update, context): ...
async def cmd_plan(update, context): ...
async def cmd_focus(update, context): ...
async def cmd_review(update, context): ...
async def cmd_ingest(update, context): ...
```

### Guardrails (`guardrails/models.py`)

All Pydantic v2 models. Validators are defined as `@field_validator` methods.

```python
class IngestDocumentInput(BaseModel):
    file_path: str
    file_type: Literal[".txt", ".md", ".pdf", ".png", ".jpg", ".jpeg"]

class GetDailyPlanInput(BaseModel):
    mode: WorkingMode  # Literal["focus", "plan", "review"]

class SearchTasksInput(BaseModel):
    query: str  # non-empty, max 10,000 chars, no blocked keywords
    top_k: int = 5

class SendReminderInput(BaseModel):
    task_id: str
    message: str  # non-empty, max 10,000 chars

class LogInteractionInput(BaseModel):
    user_id: str
    action: str  # non-empty, max 10,000 chars

class DailyPlanOutput(BaseModel):
    tasks: list[str]       # non-empty
    reminders: list[str]   # non-empty
    tips: list[str]        # non-empty
```

### Observability Layer (`observability/logger.py`)

```python
from loguru import logger
from opentelemetry import trace

def setup_logging(log_path: str) -> None:
    logger.add(log_path, format="{message}", serialize=True)

def get_tracer() -> trace.Tracer:
    return trace.get_tracer("productivity-mcp")
```

A decorator `@observe` can be applied to agent methods to automatically log entry/exit and create OTel spans.

### Config (`config.py`)

```python
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    ANTHROPIC_API_KEY: str
    TELEGRAM_BOT_TOKEN: str
    TELEGRAM_CHAT_ID: str
    CHROMA_PERSIST_DIR: str = "./chroma_data"
    DB_PATH: str = "./productivity.db"
    LOG_PATH: str = "./logs/app.log"
    DEFAULT_MODE: str = "plan"

    model_config = SettingsConfigDict(env_file=".env")

settings = Settings()  # raises ValidationError → ConfigurationError on missing required vars
```

---

## Data Models

### SQLite Schema (`db/schema.sql`)

```sql
CREATE TABLE IF NOT EXISTS tasks (
    id          TEXT PRIMARY KEY,          -- UUID v4
    description TEXT NOT NULL,
    status      TEXT NOT NULL DEFAULT 'pending',  -- pending | in_progress | done
    created_at  TEXT NOT NULL,             -- ISO-8601 UTC
    updated_at  TEXT                       -- ISO-8601 UTC, nullable
);

CREATE TABLE IF NOT EXISTS interactions (
    id          TEXT PRIMARY KEY,          -- UUID v4
    tool_name   TEXT NOT NULL,
    input_summary TEXT NOT NULL,           -- truncated to 500 chars
    outcome     TEXT NOT NULL,             -- success | failure
    created_at  TEXT NOT NULL              -- ISO-8601 UTC
);

CREATE TABLE IF NOT EXISTS documents (
    id          TEXT PRIMARY KEY,          -- UUID v4
    file_path   TEXT NOT NULL,
    file_type   TEXT NOT NULL,
    char_count  INTEGER NOT NULL,
    ingested_at TEXT NOT NULL              -- ISO-8601 UTC
);
```

### Python Domain Models

```python
from enum import Enum
from dataclasses import dataclass
from datetime import datetime

class TaskStatus(str, Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    DONE = "done"

class WorkingMode(str, Enum):
    FOCUS = "focus"
    PLAN = "plan"
    REVIEW = "review"

@dataclass
class Task:
    id: str
    description: str
    status: TaskStatus
    created_at: datetime
    updated_at: datetime | None = None

@dataclass
class InteractionRecord:
    id: str
    tool_name: str
    input_summary: str
    outcome: str  # "success" | "failure"
    created_at: datetime

@dataclass
class DocumentRecord:
    id: str
    file_path: str
    file_type: str
    char_count: int
    ingested_at: datetime

@dataclass
class SearchHit:
    task: Task
    score: float  # cosine similarity [0, 1]
```

### Pydantic Output Models

```python
class DailyPlanOutput(BaseModel):
    tasks: list[str]      # min_length=1
    reminders: list[str]  # min_length=1
    tips: list[str]       # min_length=1

class ValidationError(BaseModel):
    field: str
    rejected_value_length: int | None
    matched_keyword: str | None
    reason: str

class OutputValidationError(BaseModel):
    schema_field: str
    received_value: Any
```

### ChromaDB Document Structure

Each entry in the ChromaDB collection `tasks`:
- `id`: task UUID (string)
- `embedding`: 384-dimensional float vector from `all-MiniLM-L6-v2`
- `document`: task description text
- `metadata`: `{"task_id": "<uuid>", "status": "<status>"}`

---

## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system — essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

### Property 1: Guardrails reject oversized inputs

*For any* string field value whose length exceeds 10,000 characters, the Guardrails SHALL reject the input and return a `ValidationError` without invoking any agent.

**Validates: Requirements 7.3**

### Property 2: Guardrails reject blocked keywords

*For any* string field value that contains at least one keyword from the configured blocklist, the Guardrails SHALL reject the input and return a `ValidationError` identifying the matched keyword.

**Validates: Requirements 7.4**

### Property 3: Guardrails reject whitespace-only inputs

*For any* string field value composed entirely of whitespace characters (spaces, tabs, newlines), the Guardrails SHALL reject the input and return a `ValidationError`.

**Validates: Requirements 7.2**

### Property 4: Task retrieval round-trip

*For any* non-empty task description string, embedding it, upserting it into ChromaDB, then querying ChromaDB with the same description string SHALL return that task as the top result with the highest similarity score.

**Validates: Requirements 4.1, 4.2, 12.5**

### Property 5: DailyPlanOutput schema completeness

*For any* Claude API response that is accepted by the `DailyPlanOutput` Pydantic schema, the resulting object SHALL contain at least one task string, at least one reminder string, and at least one motivational tip string.

**Validates: Requirements 5.4, 8.2**

### Property 6: Telegram message length invariant

*For any* `DailyPlanOutput` object, the Delivery_Agent's formatting and splitting logic SHALL produce a list of message segments where every segment has length ≤ 4,096 characters.

**Validates: Requirements 8.4, 8.5**

### Property 7: Task insertion increases task count

*For any* non-empty task description, inserting it into the Database via the Task_Agent SHALL increase the total task count by exactly one, and the new task SHALL be retrievable by its assigned identifier.

**Validates: Requirements 3.1**

---

## Error Handling

### Error Taxonomy

| Error Type | Source | Handling |
|---|---|---|
| `ConfigurationError` | Startup | Log + exit with non-zero code |
| `ValidationError` (input) | Guardrails | Return structured error to caller; do not invoke Orchestrator |
| `OutputValidationError` | Guardrails | Planner retries up to 2 times; returns structured error on exhaustion |
| `ParseError` | Document_Agent | Return structured error with file path and reason |
| `UnsupportedFileTypeError` | Document_Agent | Return structured error with file type |
| `TaskNotFoundError` | Task_Agent | Return structured error with missing task ID |
| `TelegramDeliveryError` | Delivery_Agent | Log at ERROR level; return structured error to Orchestrator |
| `ClaudeAPIError` | Planner_Agent | Retry up to 2 times; log each failure; return structured error |

### Error Response Shape

All structured errors returned from agents and the MCP server follow a consistent shape:

```python
class AgentError(BaseModel):
    error_type: str       # e.g. "TaskNotFoundError"
    component: str        # e.g. "Task_Agent"
    message: str          # human-readable
    detail: dict          # error-specific fields (task_id, file_path, etc.)
    timestamp: str        # ISO-8601 UTC
```

### Retry Strategy

- **Planner_Agent → Claude API**: exponential backoff, max 3 attempts (1 + 2 retries), 1s / 2s delays
- **Delivery_Agent → Telegram API**: single retry after 2s on network error; log and return error on second failure
- All retries are logged at WARNING level with attempt number

### Startup Validation

`config.py` raises `ConfigurationError` (a subclass of `RuntimeError`) if any of `ANTHROPIC_API_KEY`, `TELEGRAM_BOT_TOKEN`, or `TELEGRAM_CHAT_ID` are absent or empty. The MCP server entry point catches this and exits with code 1.

---

## Testing Strategy

### Overview

The test suite uses `pytest` with the following complementary approaches:

- **Unit tests**: verify specific behaviors with concrete examples and mocked dependencies
- **Property-based tests**: verify universal invariants across randomly generated inputs using `hypothesis`
- **Integration tests**: verify wiring between components using in-memory SQLite and a temporary ChromaDB directory

All external services (Claude API, Telegram Bot API, ChromaDB in integration-sensitive paths) are mocked using `unittest.mock` or `pytest-mock` to ensure determinism and avoid live credentials.

### Test Structure

```
tests/
├── conftest.py                  # shared fixtures (in-memory DB, temp chroma dir, mock agents)
├── test_document_agent.py       # unit tests for .txt, .pdf, image parsing; error cases
├── test_task_agent.py           # unit tests for insert, update, retrieve, delete, interactions
├── test_retrieval_agent.py      # unit + property tests for embed/search round-trip
├── test_planner_agent.py        # unit tests for plan generation, schema validation, retry logic
├── test_delivery_agent.py       # unit tests for formatting, message splitting
├── test_guardrails.py           # unit + property tests for input/output validation
├── test_orchestrator.py         # integration tests for full workflow paths
└── test_mcp_server.py           # unit tests for MCP tool handlers
```

### Property-Based Tests (Hypothesis)

The property-based tests use `hypothesis` with a minimum of 100 examples per test. Each test is tagged with a comment referencing the design property it validates.

**Feature: productivity-mcp, Property 1: Guardrails reject oversized inputs**
```python
@given(st.text(min_size=10_001))
@settings(max_examples=100)
def test_guardrails_reject_oversized_string(s): ...
```

**Feature: productivity-mcp, Property 2: Guardrails reject blocked keywords**
```python
@given(st.text(), st.sampled_from(BLOCKLIST))
@settings(max_examples=100)
def test_guardrails_reject_blocked_keyword(text, keyword): ...
```

**Feature: productivity-mcp, Property 3: Guardrails reject whitespace-only inputs**
```python
@given(st.text(alphabet=" \t\n\r", min_size=1))
@settings(max_examples=100)
def test_guardrails_reject_whitespace_only(s): ...
```

**Feature: productivity-mcp, Property 4: Task retrieval round-trip**
```python
@given(st.text(min_size=1, max_size=500))
@settings(max_examples=100)
def test_retrieval_round_trip(description): ...
```

**Feature: productivity-mcp, Property 5: DailyPlanOutput schema completeness**
```python
@given(st.lists(st.text(min_size=1), min_size=1),
       st.lists(st.text(min_size=1), min_size=1),
       st.lists(st.text(min_size=1), min_size=1))
@settings(max_examples=100)
def test_daily_plan_output_completeness(tasks, reminders, tips): ...
```

**Feature: productivity-mcp, Property 6: Telegram message length invariant**
```python
@given(st.text(min_size=1, max_size=50_000))
@settings(max_examples=100)
def test_message_split_length_invariant(text): ...
```

**Feature: productivity-mcp, Property 7: Task insertion increases task count**
```python
@given(st.text(min_size=1, max_size=500))
@settings(max_examples=100)
def test_task_insertion_count(description): ...
```

### Unit Test Coverage Targets

| Component | Key scenarios |
|---|---|
| Document_Agent | `.txt` read, `.pdf` text extraction, `.pdf` OCR fallback, image OCR, missing file error, unsupported type error |
| Task_Agent | insert returns Task with UUID, update status, get by status ordered by created_at, delete, not-found error, get_interactions with limit |
| Retrieval_Agent | embed+upsert, search returns top-k, fewer-than-k results returns all, re-embed on update |
| Planner_Agent | focus mode limits to 3 tasks, review mode includes completed summary, plan mode covers all tasks, retry on validation failure, error after 3 failures |
| Delivery_Agent | format_daily_plan produces Markdown, split at 4096, Telegram error logged and returned |
| Guardrails | valid inputs pass, empty string rejected, 10,001-char string rejected, blocked keyword rejected, invalid WorkingMode rejected, DailyPlanOutput with empty list rejected |
| MCP Server | each tool returns correct shape, validation error short-circuits Orchestrator |

### Mocking Strategy

- **Claude API**: `unittest.mock.AsyncMock` returning pre-built JSON strings
- **Telegram Bot API**: `unittest.mock.AsyncMock` on `bot.send_message`
- **ChromaDB**: real `chromadb.EphemeralClient()` in tests (no disk I/O)
- **SQLite**: `":memory:"` database initialized from `schema.sql` in `conftest.py`
- **pytesseract / pypdf2**: `unittest.mock.patch` returning fixture strings
