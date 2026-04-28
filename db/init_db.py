"""
Database initialisation module for productivity-mcp.

Reads db/schema.sql and applies it to the SQLite database at the path
configured by ``config.settings.DB_PATH``.  Safe to call multiple times
because every CREATE statement uses ``IF NOT EXISTS``.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path


# Path to the SQL schema file, relative to this module's directory.
_SCHEMA_PATH = Path(__file__).parent / "schema.sql"


def init_db(db_path: str) -> None:
    """Create all tables in the SQLite database at *db_path*.

    Parameters
    ----------
    db_path:
        Filesystem path to the SQLite database file.  Pass ``":memory:"``
        for an in-memory database (useful in tests).
    """
    schema_sql = _SCHEMA_PATH.read_text(encoding="utf-8")
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(schema_sql)
        conn.commit()
    finally:
        conn.close()


if __name__ == "__main__":
    # Allow running directly: ``python -m db.init_db``
    # Imports config only when executed as a script so that tests can call
    # init_db(":memory:") without needing a valid .env file.
    from config import settings  # noqa: PLC0415

    init_db(settings.DB_PATH)
    print(f"Database initialised at: {settings.DB_PATH}")
