-- productivity-mcp SQLite schema
-- All timestamps stored as ISO-8601 UTC strings
-- All IDs stored as UUID v4 strings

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
