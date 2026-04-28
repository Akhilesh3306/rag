# Tasks

## Task List

- [x] 1. Project scaffolding and configuration
  - [x] 1.1 Create the directory structure: `agents/`, `mcp_server/`, `rag/`, `db/`, `guardrails/`, `observability/`, `telegram_bot/`, `tests/`, `sample_docs/`, `logs/`
  - [x] 1.2 Create `config.py` using `pydantic-settings` `BaseSettings` that reads all required environment variables (`ANTHROPIC_API_KEY`, `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`, `CHROMA_PERSIST_DIR`, `DB_PATH`, `LOG_PATH`, `DEFAULT_MODE`) and raises `ConfigurationError` on missing required vars
  - [x] 1.3 Create `.env.example` listing all environment variables with placeholder values and inline comments
  - [x] 1.4 Create `requirements.txt` with all direct Python dependencies pinned to versions compatible with Python 3.11+
  - [x] 1.5 Create `sample_docs/sample_todo.txt`, `sample_docs/sample_meeting_notes.txt`, and `sample_docs/sample_email.txt` with realistic content

- [x] 2. Database schema and Task Agent
  - [x] 2.1 Create `db/schema.sql` defining the `tasks`, `interactions`, and `documents` tables with the schema specified in the design document
  - [x] 2.2 Create `db/init_db.py` that initializes a SQLite database from `schema.sql` using the `DB_PATH` config value
  - [x] 2.3 Implement `agents/task_agent.py` with `TaskAgent` class containing `insert_task`, `update_task_status`, `get_tasks`, `delete_task`, `log_interaction`, `get_interactions`, and `log_document` methods using parameterized queries
  - [x] 2.4 Write unit tests in `tests/test_task_agent.py` covering insert, update, retrieve (ordered by `created_at`), delete, not-found error, and `get_interactions` with limit using an in-memory SQLite database

- [x] 3. Guardrails — input and output validation
  - [x] 3.1 Implement `guardrails/models.py` with Pydantic v2 models: `IngestDocumentInput`, `GetDailyPlanInput`, `SearchTasksInput`, `SendReminderInput`, `LogInteractionInput`, `DailyPlanOutput`, `ValidationError`, and `OutputValidationError`
  - [x] 3.2 Add `@field_validator` methods to all string fields enforcing: non-empty after strip, max 10,000 characters, and no blocked keywords from a configurable `BLOCKLIST`
  - [x] 3.3 Add `WorkingMode` enum validation to `GetDailyPlanInput` rejecting any value not in `{focus, plan, review}`
  - [x] 3.4 Write unit tests in `tests/test_guardrails.py` covering valid inputs, empty string rejection, oversized string rejection, blocked keyword rejection, and invalid `WorkingMode` rejection
  - [x] 3.5 Write property-based tests in `tests/test_guardrails.py` using `hypothesis`:
    - Property 1: for all strings with length > 10,000, Guardrails rejects the input (Feature: productivity-mcp, Property 1)
    - Property 2: for all strings containing a blocked keyword, Guardrails rejects the input (Feature: productivity-mcp, Property 2)
    - Property 3: for all whitespace-only strings, Guardrails rejects the input (Feature: productivity-mcp, Property 3)

- [x] 4. Observability layer
  - [x] 4.1 Implement `observability/logger.py` with `setup_logging(log_path)` that configures `loguru` to write serialized JSON to the specified file path
  - [x] 4.2 Implement `get_tracer()` in `observability/logger.py` that initializes and returns a basic OpenTelemetry tracer named `productivity-mcp`
  - [x] 4.3 Implement an `@observe` decorator in `observability/logger.py` that logs agent name, method name, input summary (truncated to 200 chars), and invocation timestamp on entry, and logs exceptions at ERROR level with component name, exception type, message, and stack trace

- [x] 5. Document Agent
  - [x] 5.1 Implement `agents/document_agent.py` with `DocumentAgent` class and `parse(file_path, file_type)` method
  - [x] 5.2 Implement `_parse_text` for `.txt` and `.md` files using `Path.read_text(encoding="utf-8")`
  - [x] 5.3 Implement `_parse_pdf` using `pypdf2.PdfReader`; add OCR fallback via `pytesseract` + `Pillow` (via `pdf2image`) for pages yielding fewer than 10 characters
  - [x] 5.4 Implement `_parse_image` for `.png`, `.jpg`, `.jpeg` using `pytesseract.image_to_string(PIL.Image.open(path))`
  - [x] 5.5 Return structured `AgentError` for missing/unreadable file paths and unsupported file types
  - [x] 5.6 Persist a `DocumentRecord` to the database via `TaskAgent.log_document` on successful parse
  - [x] 5.7 Write unit tests in `tests/test_document_agent.py` covering `.txt` read, `.pdf` text extraction, `.pdf` OCR fallback (< 10 chars/page), image OCR, missing file error, and unsupported type error using mocked `pypdf2` and `pytesseract`

- [x] 6. Retrieval Agent and RAG
  - [x] 6.1 Implement `rag/embedder.py` initializing `SentenceTransformer("all-MiniLM-L6-v2")` once at module level and exposing an `embed(text: str) -> list[float]` function
  - [x] 6.2 Implement `agents/retrieval_agent.py` with `RetrievalAgent` class using `chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)` and a collection named `tasks`
  - [x] 6.3 Implement `embed_and_upsert(task_id, description)` that embeds the description and upserts into ChromaDB with the task ID as the document ID
  - [x] 6.4 Implement `search(query, top_k=5)` that embeds the query and returns up to `top_k` `SearchHit` objects with cosine similarity scores; return all available results if collection size < top_k
  - [x] 6.5 Implement `delete(task_id)` to remove a vector from ChromaDB
  - [x] 6.6 Write unit tests in `tests/test_retrieval_agent.py` using `chromadb.EphemeralClient()` covering embed+upsert, search returns top-k, fewer-than-k returns all, and re-embed on update
  - [x] 6.7 Write a property-based test in `tests/test_retrieval_agent.py` using `hypothesis`:
    - Property 4: for any non-empty task description, embedding then storing then retrieving by the same description returns the original task as the top result (Feature: productivity-mcp, Property 4)

- [x] 7. Planner Agent
  - [x] 7.1 Implement `agents/planner_agent.py` with `PlannerAgent` class and async `generate_plan(mode, tasks)` method
  - [x] 7.2 Implement `_build_prompt(mode, tasks)` that constructs a Claude prompt including the working mode and task list; for `focus` mode limit to 3 highest-priority tasks; for `review` mode include completed task summary; for `plan` mode include all pending tasks grouped by priority
  - [x] 7.3 Call the Claude API (`claude-sonnet-4-20250514`) requesting JSON output and validate the response against `DailyPlanOutput` via Guardrails
  - [x] 7.4 Implement retry logic: up to 3 total attempts (1 initial + 2 retries) with 1s/2s exponential backoff on `OutputValidationError`; return structured error after exhaustion
  - [x] 7.5 Write unit tests in `tests/test_planner_agent.py` covering: valid response returns `DailyPlanOutput`, invalid response triggers retry (verify 3 Claude API calls), focus mode prompt contains correct instruction, review mode prompt contains correct instruction, plan mode prompt contains correct instruction; use `AsyncMock` for Claude API

- [x] 8. Delivery Agent
  - [x] 8.1 Implement `agents/delivery_agent.py` with `DeliveryAgent` class
  - [x] 8.2 Implement `format_daily_plan(plan: DailyPlanOutput) -> str` that produces a human-readable Telegram Markdown-formatted string from a `DailyPlanOutput`
  - [x] 8.3 Implement `_split_message(text, limit=4096) -> list[str]` that splits text into segments each ≤ 4,096 characters
  - [x] 8.4 Implement async `send_message(text, chat_id)` using `python-telegram-bot` v20 async API; log and return structured error on network/API failure
  - [x] 8.5 Write unit tests in `tests/test_delivery_agent.py` covering: `format_daily_plan` produces Markdown output, `_split_message` splits correctly at 4096, Telegram API error is logged and returned as structured error
  - [x] 8.6 Write a property-based test in `tests/test_delivery_agent.py` using `hypothesis`:
    - Property 6: for any text input, `_split_message` produces segments all ≤ 4,096 characters (Feature: productivity-mcp, Property 6)

- [x] 9. Orchestrator
  - [x] 9.1 Implement `agents/orchestrator.py` with `Orchestrator` class holding references to all five sub-agents
  - [x] 9.2 Implement `ingest_document(file_path, file_type)`: call `DocumentAgent.parse`, pass extracted text to `TaskAgent` for task insertion, call `RetrievalAgent.embed_and_upsert` for each new task, log `DocumentRecord`, return task count
  - [x] 9.3 Implement `get_daily_plan(mode)`: retrieve pending tasks via `TaskAgent.get_tasks`, call `PlannerAgent.generate_plan`, log interaction, return `DailyPlanOutput`
  - [x] 9.4 Implement `search_tasks(query, top_k)`: call `RetrievalAgent.search`, log interaction, return `SearchResult`
  - [x] 9.5 Implement `send_reminder(task_id, message)`: retrieve task via `TaskAgent`, format reminder, call `DeliveryAgent.send_message`, log interaction, return `DeliveryResult`
  - [x] 9.6 Implement `log_interaction(user_id, action)`: insert `InteractionRecord` via `TaskAgent.log_interaction`, return acknowledgement
  - [x] 9.7 Apply `@observe` decorator to all Orchestrator methods for structured logging and OTel span creation
  - [x] 9.8 Write integration tests in `tests/test_orchestrator.py` covering the full `ingest_document` and `get_daily_plan` workflows using in-memory SQLite, ephemeral ChromaDB, and mocked Claude/Telegram APIs

- [x] 10. MCP Server
  - [x] 10.1 Implement `mcp_server/server.py` using the `mcp` Python SDK `Server` class, registering all five tools: `ingest_document`, `get_daily_plan`, `search_tasks`, `send_reminder`, `log_interaction`
  - [x] 10.2 Each tool handler must: instantiate the corresponding Pydantic input model (returning structured `ValidationError` on failure without calling Orchestrator), call the appropriate `Orchestrator` method, log the interaction, and return a structured dict response
  - [x] 10.3 Create `mcp_server/__main__.py` entry point that initializes config, sets up logging, initializes the database, and runs the MCP server via `stdio_server`
  - [x] 10.4 Write unit tests in `tests/test_mcp_server.py` covering: each tool returns correct response shape with valid input, validation error short-circuits Orchestrator for invalid input, all five tool names are registered

- [x] 11. Telegram Bot
  - [x] 11.1 Implement `telegram_bot/bot.py` using `python-telegram-bot` v20 with async handlers for `/start`, `/plan`, `/focus`, `/review`, and `/ingest <file_path>`
  - [x] 11.2 `/start` handler sends a welcome message listing all available commands and their descriptions
  - [x] 11.3 `/plan`, `/focus`, `/review` handlers call `Orchestrator.get_daily_plan` with the corresponding `WorkingMode` and send the formatted result via `DeliveryAgent`
  - [x] 11.4 `/ingest <file_path>` handler calls `Orchestrator.ingest_document` and sends a confirmation message with the number of tasks extracted
  - [x] 11.5 Write unit tests in `tests/test_telegram_bot.py` (or include in `test_delivery_agent.py`) covering each command handler with mocked Orchestrator and mocked Telegram `Update`/`Context`

- [x] 12. Interaction tracking
  - [x] 12.1 Ensure every successful MCP tool invocation inserts an `InteractionRecord` with tool name, input summary (truncated to 500 chars), timestamp, and outcome (`success`/`failure`)
  - [x] 12.2 Ensure `PlannerAgent.generate_plan` inserts an `InteractionRecord` containing the working mode and number of tasks in the plan
  - [x] 12.3 Ensure `DeliveryAgent.send_message` inserts an `InteractionRecord` containing message type and delivery timestamp on success
  - [x] 12.4 Verify `TaskAgent.get_interactions` returns records ordered by `created_at` descending with the optional `limit` parameter defaulting to 50

- [x] 13. Property-based tests for task insertion and DailyPlanOutput
  - [x] 13.1 Write a property-based test in `tests/test_task_agent.py` using `hypothesis`:
    - Property 7: for any non-empty task description, inserting it increases the task count by exactly one and the task is retrievable by its ID (Feature: productivity-mcp, Property 7)
  - [x] 13.2 Write a property-based test in `tests/test_guardrails.py` or `tests/test_planner_agent.py` using `hypothesis`:
    - Property 5: for any valid `DailyPlanOutput` instance, all three lists (tasks, reminders, tips) are non-empty (Feature: productivity-mcp, Property 5)

- [x] 14. Documentation
  - [x] 14.1 Create `README.md` with: project description, ASCII architecture diagram showing all major components and their relationships, full tech stack, step-by-step setup instructions, usage examples for each Telegram command and MCP tool, explanation of RAG and multi-agent concepts, and instructions for running the test suite
  - [x] 14.2 Verify `tests/conftest.py` provides shared fixtures: in-memory SQLite database initialized from `schema.sql`, temporary ChromaDB directory, and mock agent instances
