"""Split extracted PDF pages into overlapping text chunks.

Smaller overlapping chunks improve semantic search accuracy because each
embedding focuses on one specific topic while preserving context at boundaries.
"""

from dataclasses import dataclass

from src.pdf_loader import ExtractedPage


@dataclass(frozen=True)
class TextChunk:
    """A chunk of text with metadata linking back to its source PDF page."""

    chunk_id: str
    text: str
    source: str
    page_number: int
    chunk_index: int


def chunk_text(text: str, chunk_size: int = 500, chunk_overlap: int = 100) -> list[str]:
    """Split a string into overlapping chunks, avoiding mid-word cuts when possible.

    Args:
        text: Input text to split.
        chunk_size: Maximum character length per chunk.
        chunk_overlap: Number of overlapping characters between consecutive chunks.

    Returns:
        A list of non-empty text chunks.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size.")

    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    step = chunk_size - chunk_overlap

    while start < len(cleaned):
        end = min(start + chunk_size, len(cleaned))

        # Snap to the nearest space so we don't slice a word in half.
        if end < len(cleaned):
            space_idx = cleaned.rfind(" ", start + step // 2, end)
            if space_idx != -1:
                end = space_idx

        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= len(cleaned):
            break
        start = max(end - chunk_overlap, start + 1)

    return chunks


def chunk_pages(
    pages: list[ExtractedPage],
    chunk_size: int = 500,
    chunk_overlap: int = 100,
) -> list[TextChunk]:
    """Convert extracted PDF pages into a flat list of TextChunk objects."""
    all_chunks: list[TextChunk] = []

    for page in pages:
        pieces = chunk_text(page.text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        for idx, piece in enumerate(pieces):
            chunk_id = f"{page.source}::p{page.page_number}::c{idx}"
            all_chunks.append(
                TextChunk(
                    chunk_id=chunk_id,
                    text=piece,
                    source=page.source,
                    page_number=page.page_number,
                    chunk_index=idx,
                )
            )

    return all_chunks
