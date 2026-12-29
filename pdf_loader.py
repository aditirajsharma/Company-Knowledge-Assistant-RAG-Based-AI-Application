"""PDF validation and page-level text extraction using PyPDF.

Each extracted page keeps its source filename and 1-based page number
so the RAG pipeline can cite exact sources later.
"""

from dataclasses import dataclass
import io
from pathlib import Path
from typing import BinaryIO, Iterable

from pypdf import PdfReader
from pypdf.errors import PdfReadError


@dataclass(frozen=True)
class ExtractedPage:
    """Text extracted from a single PDF page along with its metadata."""

    text: str
    source: str
    page_number: int


def validate_pdf_filename(filename: str) -> None:
    """Ensure the uploaded file has a valid `.pdf` extension."""
    if not filename or not filename.strip():
        raise ValueError("Filename cannot be empty.")
    if Path(filename).suffix.lower() != ".pdf":
        raise ValueError(f"Unsupported file type for '{filename}'. Only .pdf files are allowed.")


def _read_bytes(file_obj: BinaryIO | bytes) -> bytes:
    """Normalize raw bytes or a file-like object into bytes."""
    if isinstance(file_obj, (bytes, bytearray)):
        return bytes(file_obj)
    # Streamlit UploadedFile and standard binary streams both support .read()
    if hasattr(file_obj, "seek"):
        file_obj.seek(0)
    return file_obj.read()


def extract_pages_from_pdf(file_obj: BinaryIO | bytes, filename: str) -> list[ExtractedPage]:
    """Validate a PDF and extract non-empty text page by page.

    Args:
        file_obj: Raw PDF bytes or a binary file-like object.
        filename: Original name of the uploaded PDF file.

    Returns:
        A list of ExtractedPage objects (1-based page numbers).

    Raises:
        ValueError: If the file is not a PDF, is empty, is corrupted,
            or contains no extractable text.
    """
    validate_pdf_filename(filename)

    raw_bytes = _read_bytes(file_obj)
    if not raw_bytes:
        raise ValueError(f"'{filename}' is empty (0 bytes).")

    try:
        reader = PdfReader(io.BytesIO(raw_bytes))
    except (PdfReadError, Exception) as exc:
        raise ValueError(f"Could not read '{filename}' as a valid PDF: {exc}") from exc

    if reader.is_encrypted:
        raise ValueError(f"'{filename}' is password-protected and cannot be read.")

    extracted_pages: list[ExtractedPage] = []
    for page_num, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            extracted_pages.append(
                ExtractedPage(text=text, source=filename, page_number=page_num)
            )

    if not extracted_pages:
        raise ValueError(
            f"No extractable text found in '{filename}'. "
            "The PDF may be empty or contain only scanned images."
        )

    return extracted_pages


def load_multiple_pdfs(
    files: Iterable[tuple[BinaryIO | bytes, str]],
) -> tuple[list[ExtractedPage], list[str]]:
    """Extract pages from multiple PDFs without letting one bad file stop the batch.

    Returns:
        A tuple of (extracted_pages, error_messages).
    """
    all_pages: list[ExtractedPage] = []
    errors: list[str] = []

    for file_obj, filename in files:
        try:
            pages = extract_pages_from_pdf(file_obj, filename)
            all_pages.extend(pages)
        except ValueError as exc:
            errors.append(str(exc))

    return all_pages, errors
