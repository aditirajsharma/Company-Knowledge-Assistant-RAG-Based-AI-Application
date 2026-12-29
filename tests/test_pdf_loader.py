"""Unit tests for Phase 2 PDF validation and text extraction."""

import io
import unittest

from src.pdf_loader import (
    ExtractedPage,
    extract_pages_from_pdf,
    load_multiple_pdfs,
    validate_pdf_filename,
)


def _build_minimal_pdf(pages_text: list[str]) -> bytes:
    """Build a minimal valid multi-page PDF in memory for testing.

    Each entry in `pages_text` becomes one PDF page containing that text.
    """
    objects: list[bytes] = []

    # Object 1: Catalog, Object 2: Pages
    page_ids = []
    next_id = 3
    font_id = next_id + len(pages_text) * 2

    for _ in pages_text:
        page_ids.append(next_id)
        next_id += 2

    kids_str = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
    objects.append(
        f"2 0 obj\n<< /Type /Pages /Kids [{kids_str}] /Count {len(pages_text)} >>\nendobj\n".encode(
            "ascii"
        )
    )

    for idx, text in enumerate(pages_text):
        page_id = page_ids[idx]
        content_id = page_id + 1
        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")

        objects.append(
            (
                f"{page_id} 0 obj\n"
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 {font_id} 0 R >> >> "
                f"/Contents {content_id} 0 R >>\nendobj\n"
            ).encode("ascii")
        )
        objects.append(
            (
                f"{content_id} 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("ascii")
                + stream
                + b"\nendstream\nendobj\n"
            )
        )

    objects.append(
        f"{font_id} 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n".encode(
            "ascii"
        )
    )

    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(pdf))
        pdf.extend(obj)

    xref_pos = len(pdf)
    pdf.extend(f"xref\n0 {len(offsets)}\n".encode("ascii"))
    pdf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        pdf.extend(f"{off:010d} 00000 n \n".encode("ascii"))

    pdf.extend(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "ascii"
        )
    )
    return bytes(pdf)


class TestPdfLoader(unittest.TestCase):
    """Verify PDF validation, text extraction, and error handling."""

    def test_validate_pdf_filename_rejects_non_pdf(self) -> None:
        with self.assertRaises(ValueError):
            validate_pdf_filename("notes.txt")
        with self.assertRaises(ValueError):
            validate_pdf_filename("")

    def test_extract_pages_preserves_text_and_metadata(self) -> None:
        pdf_bytes = _build_minimal_pdf(["Company leave policy", "Expense reimbursement rules"])
        pages = extract_pages_from_pdf(io.BytesIO(pdf_bytes), "handbook.pdf")

        self.assertEqual(len(pages), 2)
        self.assertEqual(
            pages[0],
            ExtractedPage(text="Company leave policy", source="handbook.pdf", page_number=1),
        )
        self.assertEqual(
            pages[1],
            ExtractedPage(
                text="Expense reimbursement rules", source="handbook.pdf", page_number=2
            ),
        )

    def test_empty_bytes_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            extract_pages_from_pdf(b"", "empty.pdf")

    def test_corrupt_pdf_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            extract_pages_from_pdf(b"not a real pdf", "broken.pdf")

    def test_pdf_without_text_raises_value_error(self) -> None:
        blank_pdf = _build_minimal_pdf([""])
        with self.assertRaises(ValueError):
            extract_pages_from_pdf(blank_pdf, "blank.pdf")

    def test_load_multiple_pdfs_collects_pages_and_errors(self) -> None:
        valid_pdf = _build_minimal_pdf(["Remote work policy"])
        files = [
            (valid_pdf, "remote.pdf"),
            (b"bad data", "corrupt.pdf"),
            (b"hello", "readme.txt"),
        ]
        pages, errors = load_multiple_pdfs(files)

        self.assertEqual(len(pages), 1)
        self.assertEqual(pages[0].source, "remote.pdf")
        self.assertEqual(len(errors), 2)


if __name__ == "__main__":
    unittest.main()
