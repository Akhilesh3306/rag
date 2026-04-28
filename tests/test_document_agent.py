"""
Unit tests for agents/document_agent.py

Uses an in-memory SQLite database and mocks for PyPDF2, pytesseract, and
pdf2image so that tests are deterministic and do not require external tools.

Because PyPDF2, pytesseract, Pillow (PIL), and pdf2image may not be installed
in the test environment, we inject mock modules into sys.modules before
importing DocumentAgent so that the lazy imports inside _parse_pdf and
_parse_image resolve to our mocks.
"""

from __future__ import annotations

import sqlite3
import sys
import types
import uuid
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# ---------------------------------------------------------------------------
# Inject stub modules for optional heavy dependencies before importing the
# agent, so that the lazy `import PyPDF2` / `import pytesseract` / etc.
# inside the agent methods resolve to our mocks.
# ---------------------------------------------------------------------------

def _make_stub(name: str) -> types.ModuleType:
    mod = types.ModuleType(name)
    sys.modules[name] = mod
    return mod


# PyPDF2 stub
if "PyPDF2" not in sys.modules:
    _make_stub("PyPDF2")

# pytesseract stub
if "pytesseract" not in sys.modules:
    _make_stub("pytesseract")

# Pillow stubs (PIL and PIL.Image)
if "PIL" not in sys.modules:
    _pil = _make_stub("PIL")
    _pil_image = _make_stub("PIL.Image")
    _pil.Image = _pil_image

# pdf2image stub
if "pdf2image" not in sys.modules:
    _make_stub("pdf2image")

# Now it's safe to import the agent
from agents.document_agent import AgentError, DocumentAgent  # noqa: E402
from agents.task_agent import TaskAgent  # noqa: E402

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

_SCHEMA_PATH = Path(__file__).parent.parent / "db" / "schema.sql"


@pytest.fixture()
def conn() -> sqlite3.Connection:
    """In-memory SQLite connection with the schema applied."""
    c = sqlite3.connect(":memory:")
    schema_sql = _SCHEMA_PATH.read_text(encoding="utf-8")
    c.executescript(schema_sql)
    c.commit()
    return c


@pytest.fixture()
def task_agent(conn: sqlite3.Connection) -> TaskAgent:
    """TaskAgent backed by the in-memory connection."""
    return TaskAgent(db_path=":memory:", conn=conn)


@pytest.fixture()
def doc_agent(task_agent: TaskAgent) -> DocumentAgent:
    """DocumentAgent wired to the in-memory TaskAgent."""
    return DocumentAgent(task_agent=task_agent)


# ---------------------------------------------------------------------------
# Helper: create a real temporary text file
# ---------------------------------------------------------------------------

@pytest.fixture()
def tmp_txt_file(tmp_path: Path) -> Path:
    """A real .txt file with known content."""
    f = tmp_path / "sample.txt"
    f.write_text("Hello, world!\nThis is a test.", encoding="utf-8")
    return f


@pytest.fixture()
def tmp_md_file(tmp_path: Path) -> Path:
    """A real .md file with known content."""
    f = tmp_path / "notes.md"
    f.write_text("# Meeting Notes\n\n- Action item 1\n- Action item 2", encoding="utf-8")
    return f


@pytest.fixture()
def tmp_pdf_file(tmp_path: Path) -> Path:
    """A placeholder .pdf file path (content is mocked)."""
    f = tmp_path / "document.pdf"
    f.write_bytes(b"%PDF-1.4 fake content")
    return f


@pytest.fixture()
def tmp_png_file(tmp_path: Path) -> Path:
    """A placeholder .png file path (content is mocked)."""
    f = tmp_path / "image.png"
    f.write_bytes(b"\x89PNG\r\n\x1a\n fake png")
    return f


# ---------------------------------------------------------------------------
# 5.2 — Plain text / Markdown parsing
# ---------------------------------------------------------------------------

class TestParseText:
    def test_txt_file_returns_content(self, doc_agent: DocumentAgent, tmp_txt_file: Path) -> None:
        result = doc_agent.parse(str(tmp_txt_file), ".txt")
        assert isinstance(result, str)
        assert "Hello, world!" in result

    def test_md_file_returns_content(self, doc_agent: DocumentAgent, tmp_md_file: Path) -> None:
        result = doc_agent.parse(str(tmp_md_file), ".md")
        assert isinstance(result, str)
        assert "Meeting Notes" in result

    def test_txt_file_full_content_preserved(
        self, doc_agent: DocumentAgent, tmp_txt_file: Path
    ) -> None:
        expected = tmp_txt_file.read_text(encoding="utf-8")
        result = doc_agent.parse(str(tmp_txt_file), ".txt")
        assert result == expected

    def test_txt_parse_logs_document_record(
        self, doc_agent: DocumentAgent, tmp_txt_file: Path, conn: sqlite3.Connection
    ) -> None:
        doc_agent.parse(str(tmp_txt_file), ".txt")
        row = conn.execute("SELECT file_type, char_count FROM documents").fetchone()
        assert row is not None
        assert row[0] == ".txt"
        assert row[1] > 0


# ---------------------------------------------------------------------------
# 5.3 — PDF text extraction
# ---------------------------------------------------------------------------

class TestParsePdf:
    def test_pdf_text_extraction(
        self, doc_agent: DocumentAgent, tmp_pdf_file: Path
    ) -> None:
        """PyPDF2 returns enough text — no OCR fallback needed."""
        mock_page = MagicMock()
        mock_page.extract_text.return_value = "This is extracted PDF text with enough chars."

        mock_reader = MagicMock()
        mock_reader.pages = [mock_page]

        mock_reader_cls = MagicMock(return_value=mock_reader)
        sys.modules["PyPDF2"].PdfReader = mock_reader_cls

        result = doc_agent.parse(str(tmp_pdf_file), ".pdf")

        assert isinstance(result, str)
        assert "extracted PDF text" in result

    def test_pdf_ocr_fallback_when_page_has_few_chars(
        self, doc_agent: DocumentAgent, tmp_pdf_file: Path
    ) -> None:
        """When a page yields < 10 chars, OCR fallback is triggered."""
        mock_page = MagicMock()
        mock_page.extract_text.return_value = "abc"  # < 10 chars → triggers OCR

        mock_reader = MagicMock()
        mock_reader.pages = [mock_page]

        mock_reader_cls = MagicMock(return_value=mock_reader)
        sys.modules["PyPDF2"].PdfReader = mock_reader_cls

        mock_pil_image = MagicMock()
        mock_convert = MagicMock(return_value=[mock_pil_image])
        ocr_text = "OCR extracted text from scanned page"
        sys.modules["pdf2image"].convert_from_path = mock_convert
        sys.modules["pytesseract"].image_to_string = MagicMock(return_value=ocr_text)

        result = doc_agent.parse(str(tmp_pdf_file), ".pdf")

        assert isinstance(result, str)
        assert ocr_text in result

    def test_pdf_ocr_fallback_called_for_sparse_page(
        self, doc_agent: DocumentAgent, tmp_pdf_file: Path
    ) -> None:
        """Verify convert_from_path is called with correct page index for sparse pages."""
        mock_page = MagicMock()
        mock_page.extract_text.return_value = ""  # 0 chars → triggers OCR

        mock_reader = MagicMock()
        mock_reader.pages = [mock_page]

        mock_reader_cls = MagicMock(return_value=mock_reader)
        sys.modules["PyPDF2"].PdfReader = mock_reader_cls

        mock_pil_image = MagicMock()
        mock_convert = MagicMock(return_value=[mock_pil_image])
        sys.modules["pdf2image"].convert_from_path = mock_convert
        sys.modules["pytesseract"].image_to_string = MagicMock(return_value="scanned text")

        doc_agent.parse(str(tmp_pdf_file), ".pdf")

        # convert_from_path should be called with first_page=1, last_page=1
        mock_convert.assert_called_once()
        call_kwargs = mock_convert.call_args
        assert call_kwargs.kwargs.get("first_page") == 1
        assert call_kwargs.kwargs.get("last_page") == 1

    def test_pdf_no_ocr_when_page_has_enough_chars(
        self, doc_agent: DocumentAgent, tmp_pdf_file: Path
    ) -> None:
        """When page text >= 10 chars, OCR should NOT be called."""
        mock_page = MagicMock()
        mock_page.extract_text.return_value = "This page has plenty of text content."

        mock_reader = MagicMock()
        mock_reader.pages = [mock_page]

        mock_reader_cls = MagicMock(return_value=mock_reader)
        sys.modules["PyPDF2"].PdfReader = mock_reader_cls

        mock_convert = MagicMock()
        sys.modules["pdf2image"].convert_from_path = mock_convert

        doc_agent.parse(str(tmp_pdf_file), ".pdf")

        mock_convert.assert_not_called()

    def test_pdf_multi_page_combines_text(
        self, doc_agent: DocumentAgent, tmp_pdf_file: Path
    ) -> None:
        """Text from all pages is joined."""
        page1 = MagicMock()
        page1.extract_text.return_value = "Page one content here."
        page2 = MagicMock()
        page2.extract_text.return_value = "Page two content here."

        mock_reader = MagicMock()
        mock_reader.pages = [page1, page2]

        mock_reader_cls = MagicMock(return_value=mock_reader)
        sys.modules["PyPDF2"].PdfReader = mock_reader_cls

        result = doc_agent.parse(str(tmp_pdf_file), ".pdf")

        assert "Page one content here." in result
        assert "Page two content here." in result

    def test_pdf_parse_logs_document_record(
        self, doc_agent: DocumentAgent, tmp_pdf_file: Path, conn: sqlite3.Connection
    ) -> None:
        mock_page = MagicMock()
        mock_page.extract_text.return_value = "Enough text to skip OCR fallback."

        mock_reader = MagicMock()
        mock_reader.pages = [mock_page]

        sys.modules["PyPDF2"].PdfReader = MagicMock(return_value=mock_reader)

        doc_agent.parse(str(tmp_pdf_file), ".pdf")

        row = conn.execute("SELECT file_type FROM documents").fetchone()
        assert row is not None
        assert row[0] == ".pdf"


# ---------------------------------------------------------------------------
# 5.4 — Image OCR
# ---------------------------------------------------------------------------

class TestParseImage:
    def test_png_image_ocr(
        self, doc_agent: DocumentAgent, tmp_png_file: Path
    ) -> None:
        ocr_text = "Text extracted from PNG image"
        mock_pil_image = MagicMock()
        sys.modules["PIL.Image"].open = MagicMock(return_value=mock_pil_image)
        sys.modules["pytesseract"].image_to_string = MagicMock(return_value=ocr_text)

        result = doc_agent.parse(str(tmp_png_file), ".png")

        assert isinstance(result, str)
        assert result == ocr_text

    def test_jpg_image_ocr(self, doc_agent: DocumentAgent, tmp_path: Path) -> None:
        jpg_file = tmp_path / "photo.jpg"
        jpg_file.write_bytes(b"\xff\xd8\xff fake jpg")
        ocr_text = "Text from JPG"
        mock_pil_image = MagicMock()
        sys.modules["PIL.Image"].open = MagicMock(return_value=mock_pil_image)
        sys.modules["pytesseract"].image_to_string = MagicMock(return_value=ocr_text)

        result = doc_agent.parse(str(jpg_file), ".jpg")

        assert result == ocr_text

    def test_jpeg_image_ocr(self, doc_agent: DocumentAgent, tmp_path: Path) -> None:
        jpeg_file = tmp_path / "photo.jpeg"
        jpeg_file.write_bytes(b"\xff\xd8\xff fake jpeg")
        ocr_text = "Text from JPEG"
        mock_pil_image = MagicMock()
        sys.modules["PIL.Image"].open = MagicMock(return_value=mock_pil_image)
        sys.modules["pytesseract"].image_to_string = MagicMock(return_value=ocr_text)

        result = doc_agent.parse(str(jpeg_file), ".jpeg")

        assert result == ocr_text

    def test_image_parse_logs_document_record(
        self, doc_agent: DocumentAgent, tmp_png_file: Path, conn: sqlite3.Connection
    ) -> None:
        mock_pil_image = MagicMock()
        sys.modules["PIL.Image"].open = MagicMock(return_value=mock_pil_image)
        sys.modules["pytesseract"].image_to_string = MagicMock(return_value="some text")

        doc_agent.parse(str(tmp_png_file), ".png")

        row = conn.execute("SELECT file_type FROM documents").fetchone()
        assert row is not None
        assert row[0] == ".png"

    def test_image_pil_open_called_with_path(
        self, doc_agent: DocumentAgent, tmp_png_file: Path
    ) -> None:
        mock_pil_image = MagicMock()
        mock_open_fn = MagicMock(return_value=mock_pil_image)
        sys.modules["PIL.Image"].open = mock_open_fn
        sys.modules["pytesseract"].image_to_string = MagicMock(return_value="text")

        doc_agent.parse(str(tmp_png_file), ".png")

        mock_open_fn.assert_called_once_with(tmp_png_file)


# ---------------------------------------------------------------------------
# 5.5 — Error cases
# ---------------------------------------------------------------------------

class TestErrorCases:
    def test_missing_file_returns_agent_error(
        self, doc_agent: DocumentAgent
    ) -> None:
        result = doc_agent.parse("/nonexistent/path/file.txt", ".txt")
        assert isinstance(result, AgentError)
        assert result.error_type == "ParseError"
        assert result.component == "Document_Agent"
        assert "/nonexistent/path/file.txt" in result.detail.get("file_path", "")

    def test_missing_file_error_has_timestamp(
        self, doc_agent: DocumentAgent
    ) -> None:
        result = doc_agent.parse("/no/such/file.txt", ".txt")
        assert isinstance(result, AgentError)
        assert result.timestamp  # non-empty ISO-8601 string

    def test_unsupported_file_type_returns_agent_error(
        self, doc_agent: DocumentAgent, tmp_path: Path
    ) -> None:
        f = tmp_path / "archive.zip"
        f.write_bytes(b"PK fake zip")
        result = doc_agent.parse(str(f), ".zip")
        assert isinstance(result, AgentError)
        assert result.error_type == "UnsupportedFileTypeError"
        assert result.component == "Document_Agent"

    def test_unsupported_type_error_contains_file_type(
        self, doc_agent: DocumentAgent, tmp_path: Path
    ) -> None:
        f = tmp_path / "data.csv"
        f.write_text("a,b,c", encoding="utf-8")
        result = doc_agent.parse(str(f), ".csv")
        assert isinstance(result, AgentError)
        assert ".csv" in result.detail.get("file_type", "")

    def test_unsupported_type_checked_before_file_existence(
        self, doc_agent: DocumentAgent
    ) -> None:
        """Unsupported type error should be returned even if file doesn't exist."""
        result = doc_agent.parse("/no/such/file.docx", ".docx")
        assert isinstance(result, AgentError)
        assert result.error_type == "UnsupportedFileTypeError"

    def test_missing_file_does_not_log_document_record(
        self, doc_agent: DocumentAgent, conn: sqlite3.Connection
    ) -> None:
        doc_agent.parse("/nonexistent/file.txt", ".txt")
        row = conn.execute("SELECT COUNT(*) FROM documents").fetchone()
        assert row[0] == 0

    def test_unsupported_type_does_not_log_document_record(
        self, doc_agent: DocumentAgent, tmp_path: Path, conn: sqlite3.Connection
    ) -> None:
        f = tmp_path / "file.docx"
        f.write_bytes(b"fake docx")
        doc_agent.parse(str(f), ".docx")
        row = conn.execute("SELECT COUNT(*) FROM documents").fetchone()
        assert row[0] == 0

    def test_file_type_without_leading_dot_is_accepted(
        self, doc_agent: DocumentAgent, tmp_txt_file: Path
    ) -> None:
        """File type without leading dot should still work."""
        result = doc_agent.parse(str(tmp_txt_file), "txt")
        assert isinstance(result, str)
        assert "Hello, world!" in result

    def test_file_type_case_insensitive(
        self, doc_agent: DocumentAgent, tmp_txt_file: Path
    ) -> None:
        """File type matching should be case-insensitive."""
        result = doc_agent.parse(str(tmp_txt_file), ".TXT")
        assert isinstance(result, str)
        assert "Hello, world!" in result


# ---------------------------------------------------------------------------
# 5.6 — Document record persistence
# ---------------------------------------------------------------------------

class TestDocumentRecordPersistence:
    def test_successful_parse_logs_char_count(
        self, doc_agent: DocumentAgent, tmp_txt_file: Path, conn: sqlite3.Connection
    ) -> None:
        expected_text = tmp_txt_file.read_text(encoding="utf-8")
        doc_agent.parse(str(tmp_txt_file), ".txt")
        row = conn.execute("SELECT char_count FROM documents").fetchone()
        assert row[0] == len(expected_text)

    def test_successful_parse_logs_file_path(
        self, doc_agent: DocumentAgent, tmp_txt_file: Path, conn: sqlite3.Connection
    ) -> None:
        doc_agent.parse(str(tmp_txt_file), ".txt")
        row = conn.execute("SELECT file_path FROM documents").fetchone()
        assert row[0] == str(tmp_txt_file)

    def test_successful_parse_logs_ingested_at(
        self, doc_agent: DocumentAgent, tmp_txt_file: Path, conn: sqlite3.Connection
    ) -> None:
        doc_agent.parse(str(tmp_txt_file), ".txt")
        row = conn.execute("SELECT ingested_at FROM documents").fetchone()
        assert row[0]  # non-empty timestamp string

    def test_document_record_has_unique_id(
        self, doc_agent: DocumentAgent, tmp_txt_file: Path, conn: sqlite3.Connection
    ) -> None:
        doc_agent.parse(str(tmp_txt_file), ".txt")
        row = conn.execute("SELECT id FROM documents").fetchone()
        # Should be a valid UUID
        uuid.UUID(row[0])
