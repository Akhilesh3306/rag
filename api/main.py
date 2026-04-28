"""
FastAPI backend for the productivity-mcp web interface.

Wraps the existing agents without modifying them.
All agent imports are done after sys.path adjustment so the project root
is always on the path regardless of how uvicorn is invoked.
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import uuid
from datetime import datetime, timezone
from typing import Optional

# Ensure project root is on sys.path so agent imports resolve correctly
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Apply orjson shim before chromadb is imported (Windows Python 3.13 compat)
import json as _json
import types as _types

def _patch_orjson() -> None:
    try:
        import orjson  # noqa: F401
        return
    except ImportError:
        pass
    shim = _types.ModuleType("orjson")
    shim.dumps = lambda obj, **kw: _json.dumps(obj, **kw).encode()  # type: ignore[attr-defined]
    shim.loads = _json.loads  # type: ignore[attr-defined]
    shim.OPT_NON_STR_KEYS = 0  # type: ignore[attr-defined]
    shim.OPT_SERIALIZE_NUMPY = 0  # type: ignore[attr-defined]
    shim.OPT_INDENT_2 = 0  # type: ignore[attr-defined]
    shim.JSONDecodeError = _json.JSONDecodeError  # type: ignore[attr-defined]
    shim.JSONEncodeError = ValueError  # type: ignore[attr-defined]
    sys.modules["orjson"] = shim

_patch_orjson()

import anthropic
from fastapi import FastAPI, HTTPException, Query, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, field_validator

from agents.document_agent import AgentError, DocumentAgent
from agents.planner_agent import PlannerAgent
from agents.retrieval_agent import RetrievalAgent
from agents.task_agent import (
    InteractionRecord,
    TaskAgent,
    TaskNotFoundError,
    TaskStatus,
)
from db.init_db import init_db
from guardrails.models import WorkingMode

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

app = FastAPI(title="productivity-mcp API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Lazy singletons — initialised on first request to avoid startup failures
# when .env is not present during development
# ---------------------------------------------------------------------------

_task_agent: Optional[TaskAgent] = None
_retrieval_agent: Optional[RetrievalAgent] = None
_planner_agent: Optional[PlannerAgent] = None


def _get_db_path() -> str:
    return os.environ.get("DB_PATH", "./productivity.db")


def _get_chroma_dir() -> str:
    return os.environ.get("CHROMA_PERSIST_DIR", "./chroma_data")


def _get_task_agent() -> TaskAgent:
    global _task_agent
    if _task_agent is None:
        db_path = _get_db_path()
        init_db(db_path)
        _task_agent = TaskAgent(db_path=db_path)
    return _task_agent


def _get_retrieval_agent() -> RetrievalAgent:
    global _retrieval_agent
    if _retrieval_agent is None:
        _retrieval_agent = RetrievalAgent(persist_dir=_get_chroma_dir())
    return _retrieval_agent


def _get_planner_agent() -> PlannerAgent:
    global _planner_agent
    if _planner_agent is None:
        api_key = os.environ.get("ANTHROPIC_API_KEY", "")
        client = anthropic.AsyncAnthropic(api_key=api_key)
        _planner_agent = PlannerAgent(client=client, task_agent=_get_task_agent())
    return _planner_agent


def _log(tool: str, summary: str, outcome: str = "success") -> None:
    """Fire-and-forget interaction log — never raises."""
    try:
        record = InteractionRecord(
            id=str(uuid.uuid4()),
            tool_name=tool,
            input_summary=summary[:500],
            outcome=outcome,
            created_at=datetime.now(timezone.utc),
        )
        _get_task_agent().log_interaction(record)
    except Exception:  # noqa: BLE001
        pass


# ---------------------------------------------------------------------------
# Pydantic request/response models
# ---------------------------------------------------------------------------

class StatusUpdate(BaseModel):
    status: str

    @field_validator("status")
    @classmethod
    def _validate_status(cls, v: str) -> str:
        allowed = {s.value for s in TaskStatus}
        if v not in allowed:
            raise ValueError(f"status must be one of {allowed}")
        return v


class PlanRequest(BaseModel):
    mode: str = "plan"

    @field_validator("mode")
    @classmethod
    def _validate_mode(cls, v: str) -> str:
        allowed = {"focus", "plan", "review"}
        if v not in allowed:
            raise ValueError(f"mode must be one of {allowed}")
        return v


# ---------------------------------------------------------------------------
# Helper: task dataclass → dict
# ---------------------------------------------------------------------------

def _task_to_dict(task) -> dict:
    return {
        "id": task.id,
        "description": task.description,
        "status": task.status.value if hasattr(task.status, "value") else task.status,
        "created_at": task.created_at.isoformat() if task.created_at else None,
        "updated_at": task.updated_at.isoformat() if task.updated_at else None,
    }


def _interaction_to_dict(rec) -> dict:
    return {
        "id": rec.id,
        "tool_name": rec.tool_name,
        "input_summary": rec.input_summary,
        "outcome": rec.outcome,
        "created_at": rec.created_at.isoformat() if rec.created_at else None,
    }


# ---------------------------------------------------------------------------
# GET /api/health
# ---------------------------------------------------------------------------

@app.get("/api/health")
def health():
    """Check SQLite and ChromaDB connectivity."""
    db_status = "connected"
    chroma_status = "connected"

    try:
        ta = _get_task_agent()
        ta.get_tasks()
    except Exception as exc:  # noqa: BLE001
        db_status = f"error: {exc}"

    try:
        ra = _get_retrieval_agent()
        ra._collection.count()
    except Exception as exc:  # noqa: BLE001
        chroma_status = f"error: {exc}"

    return {"status": "ok", "db": db_status, "chroma": chroma_status}


# ---------------------------------------------------------------------------
# POST /api/ingest
# ---------------------------------------------------------------------------

@app.post("/api/ingest")
async def ingest(file: UploadFile = File(...)):
    """Upload a document, parse it, and insert extracted lines as tasks."""
    filename = file.filename or "upload"
    ext = os.path.splitext(filename)[1].lower()
    if not ext:
        ext = ".txt"

    supported = {".txt", ".md", ".pdf", ".png", ".jpg", ".jpeg"}
    if ext not in supported:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Supported: {sorted(supported)}",
        )

    # Save to a temp file so DocumentAgent can read it from disk
    tmp_dir = tempfile.mkdtemp()
    tmp_path = os.path.join(tmp_dir, filename)
    try:
        with open(tmp_path, "wb") as fh:
            shutil.copyfileobj(file.file, fh)

        ta = _get_task_agent()
        ra = _get_retrieval_agent()
        doc_agent = DocumentAgent(task_agent=ta)

        parse_result = doc_agent.parse(tmp_path, ext)

        if isinstance(parse_result, AgentError):
            _log("ingest", filename, "failure")
            raise HTTPException(status_code=422, detail=parse_result.message)

        text: str = parse_result
        task_count = 0
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            task = ta.insert_task(stripped)
            try:
                ra.embed_and_upsert(task.id, task.description)
            except Exception:  # noqa: BLE001
                pass  # embedding failure is non-fatal
            task_count += 1

        _log("ingest", f"file={filename}, tasks={task_count}")
        return {
            "message": "ingested",
            "chars": len(text),
            "file": filename,
            "tasks_extracted": task_count,
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# GET /api/tasks
# ---------------------------------------------------------------------------

@app.get("/api/tasks")
def get_tasks(status: Optional[str] = Query(default=None)):
    """Return all tasks, optionally filtered by status."""
    ta = _get_task_agent()

    status_filter = None
    if status:
        try:
            status_filter = TaskStatus(status)
        except ValueError:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid status '{status}'. Must be one of: pending, in_progress, done",
            )

    tasks = ta.get_tasks(status=status_filter)
    _log("get_tasks", f"status={status}")
    return [_task_to_dict(t) for t in tasks]


# ---------------------------------------------------------------------------
# PATCH /api/tasks/{task_id}/status
# ---------------------------------------------------------------------------

@app.patch("/api/tasks/{task_id}/status")
def update_task_status(task_id: str, body: StatusUpdate):
    """Update the status of a task."""
    ta = _get_task_agent()
    try:
        updated = ta.update_task_status(task_id, TaskStatus(body.status))
    except TaskNotFoundError:
        raise HTTPException(status_code=404, detail=f"Task '{task_id}' not found")

    _log("update_task_status", f"task_id={task_id}, status={body.status}")
    return {"updated": task_id, "status": updated.status.value}


# ---------------------------------------------------------------------------
# DELETE /api/tasks/{task_id}
# ---------------------------------------------------------------------------

@app.delete("/api/tasks/{task_id}")
def delete_task(task_id: str):
    """Delete a task by ID."""
    ta = _get_task_agent()
    ra = _get_retrieval_agent()

    try:
        ta.delete_task(task_id)
    except TaskNotFoundError:
        raise HTTPException(status_code=404, detail=f"Task '{task_id}' not found")

    # Best-effort vector deletion
    try:
        ra.delete(task_id)
    except Exception:  # noqa: BLE001
        pass

    _log("delete_task", f"task_id={task_id}")
    return {"deleted": task_id}


# ---------------------------------------------------------------------------
# POST /api/plan
# ---------------------------------------------------------------------------

@app.post("/api/plan")
async def generate_plan(body: PlanRequest):
    """Generate a daily plan using the PlannerAgent."""
    ta = _get_task_agent()
    ra = _get_retrieval_agent()
    pa = _get_planner_agent()

    mode = WorkingMode(body.mode)

    # Retrieve tasks via semantic search for context, fall back to DB list
    try:
        hits = ra.search("today priorities tasks", top_k=10)
        tasks = [h.task for h in hits]
    except Exception:  # noqa: BLE001
        tasks = []

    # If search returned nothing, use DB tasks directly
    if not tasks:
        tasks = ta.get_tasks(status=TaskStatus.PENDING)

    plan_result = await pa.generate_plan(mode=mode, tasks=tasks)

    if isinstance(plan_result, AgentError):
        _log("generate_plan", f"mode={body.mode}", "failure")
        raise HTTPException(status_code=502, detail=plan_result.message)

    _log("generate_plan", f"mode={body.mode}")
    return {
        "plan": f"Daily plan ({body.mode} mode) — {len(plan_result.tasks)} tasks",
        "tasks": plan_result.tasks,
        "reminders": plan_result.reminders,
        "tips": plan_result.tips,
    }


# ---------------------------------------------------------------------------
# GET /api/search
# ---------------------------------------------------------------------------

@app.get("/api/search")
def search_tasks(
    q: str = Query(..., min_length=1),
    top_k: int = Query(default=5, ge=1, le=50),
):
    """Semantic search over tasks."""
    ra = _get_retrieval_agent()

    try:
        hits = ra.search(q, top_k=top_k)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc))

    _log("search_tasks", f"q={q[:100]}, top_k={top_k}")
    return [
        {
            "task_id": h.task.id,
            "score": round(h.score, 4),
            "description": h.task.description,
        }
        for h in hits
    ]


# ---------------------------------------------------------------------------
# GET /api/interactions
# ---------------------------------------------------------------------------

@app.get("/api/interactions")
def get_interactions(limit: int = Query(default=20, ge=1, le=200)):
    """Return recent interaction records."""
    ta = _get_task_agent()
    records = ta.get_interactions(limit=limit)
    return [_interaction_to_dict(r) for r in records]
