"""
Document Agent — file parsing and OCR for the productivity-mcp system.

Supports:
- Plain text / Markdown (.txt, .md) via Path.read_text
- PDF (.pdf) via PyPDF2; OCR fallback via pytesseract + pdf2image for sparse pages
- Images (.png, .jpg, .jpeg) via pytesseract + Pillow

On success, persists a DocumentRecord to the database via TaskAgent.log_document.
On failure, returns a structured AgentError (never raises).
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Union

from pydantic import BaseModel

from agents.task_agent import DocumentRecord, TaskAgent


# ---------------------------------------------------------------------------
# Error model
# ---------------------------------------------------------------------------

class AgentError(BaseModel):
    """Structured error returned by agents instead of raising exceptions."""

    error_type: str   # e.g. "ParseError", "UnsupportedFileTypeError"
    component: str    # e.g. "Document_Agent"
    message: str      # human-readable description
    detail: dict      # error-specific fields (file_path, file_type, etc.)
    timestamp: str    # ISO-8601 UTC


# ---------------------------------------------------------------------------
# Type alias
# ---------------------------------------------------------------------------

ParseResult = Union[str, AgentError]

# Supported file types
_TEXT_TYPES = {".txt", ".md"}
_PDF_TYPES = {".pdf"}
_IMAGE_TYPES = {".png", ".jpg", ".jpeg"}
_SUPPORTED_TYPES = _TEXT_TYPES | _PDF_TYPES | _IMAGE_TYPES

# Minimum characters per PDF page before OCR fallback is triggered
_PDF_OCR_THRESHOLD = 10


def _utc_now_iso() -> str:
    """Return the current UTC time as an ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# DocumentAgent
# ---------------------------------------------------------------------------

class DocumentAgent:
    """Parses documents and persists records via TaskAgent.

    Parameters
    ----------
    task_agent:
        A ``TaskAgent`` instance used to log successful document parses.
    """

    def __init__(self, task_agent: TaskAgent) -> None:
        self._task_agent = task_agent

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def parse(self, file_path: str, file_type: str) -> ParseResult:
        """Parse a document and return its text content or an AgentError.

        Parameters
        ----------
        file_path:
            Absolute or relative path to the file to parse.
        file_type:
            One of ``.txt``, ``.md``, ``.pdf``, ``.png``, ``.jpg``, ``.jpeg``.

        Returns
        -------
        str
            Extracted text on success.
        AgentError
            Structured error on failure (missing file, unreadable, unsupported type).
        """
        # Normalise file_type to lowercase with leading dot
        normalised_type = file_type.lower()
        if not normalised_type.startswith("."):
            normalised_type = "." + normalised_type

        # Validate file type first
        if normalised_type not in _SUPPORTED_TYPES:
            return AgentError(
                error_type="UnsupportedFileTypeError",
                component="Document_Agent",
                message=f"File type {file_type!r} is not supported.",
                detail={"file_path": file_path, "file_type": file_type},
                timestamp=_utc_now_iso(),
            )

        # Validate file existence and readability
        path = Path(file_path)
        if not path.exists():
            return AgentError(
                error_type="ParseError",
                component="Document_Agent",
                message=f"File not found: {file_path!r}",
                detail={"file_path": file_path, "reason": "File does not exist"},
                timestamp=_utc_now_iso(),
            )
        if not path.is_file():
            return AgentError(
                error_type="ParseError",
                component="Document_Agent",
                message=f"Path is not a file: {file_path!r}",
                detail={"file_path": file_path, "reason": "Path is not a regular file"},
                timestamp=_utc_now_iso(),
            )

        # Dispatch to the appropriate parser
        try:
            if normalised_type in _TEXT_TYPES:
                text = self._parse_text(path)
            elif normalised_type in _PDF_TYPES:
                text = self._parse_pdf(path)
            else:  # image types
                text = self._parse_image(path)
        except Exception as exc:  # noqa: BLE001
            return AgentError(
                error_type="ParseError",
                component="Document_Agent",
                message=f"Failed to parse {file_path!r}: {exc}",
                detail={"file_path": file_path, "reason": str(exc)},
                timestamp=_utc_now_iso(),
            )

        # Persist document record on success
        record = DocumentRecord(
            id=str(uuid.uuid4()),
            file_path=file_path,
            file_type=normalised_type,
            char_count=len(text),
            ingested_at=datetime.now(timezone.utc),
        )
        self._task_agent.log_document(record)

        return text

    # ------------------------------------------------------------------
    # Private parsers
    # ------------------------------------------------------------------

    def _parse_text(self, path: Path) -> str:
        """Read a plain-text or Markdown file as UTF-8."""
        return path.read_text(encoding="utf-8")

    def _parse_pdf(self, path: Path) -> str:
        """Extract text from a PDF using PyPDF2.

        For any page that yields fewer than ``_PDF_OCR_THRESHOLD`` characters,
        fall back to OCR via ``pdf2image`` + ``pytesseract``.
        """
        import PyPDF2  # noqa: PLC0415

        pages_text: list[str] = []

        with open(path, "rb") as fh:
            reader = PyPDF2.PdfReader(fh)
            for page_index, page in enumerate(reader.pages):
                page_text = page.extract_text() or ""
                if len(page_text) < _PDF_OCR_THRESHOLD:
                    # OCR fallback for this page (1-indexed for pdf2image)
                    import pytesseract  # noqa: PLC0415
                    from pdf2image import convert_from_path  # noqa: PLC0415

                    images = convert_from_path(
                        str(path),
                        first_page=page_index + 1,
                        last_page=page_index + 1,
                    )
                    if images:
                        page_text = pytesseract.image_to_string(images[0])
                    else:
                        page_text = ""
                pages_text.append(page_text)

        return "\n".join(pages_text)

    def _parse_image(self, path: Path) -> str:
        """Extract text from an image file using pytesseract + Pillow."""
        import pytesseract  # noqa: PLC0415
        from PIL import Image  # noqa: PLC0415

        return pytesseract.image_to_string(Image.open(path))
