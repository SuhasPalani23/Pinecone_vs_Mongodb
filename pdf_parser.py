"""PDF parsing and chunking utilities."""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import List

from pypdf import PdfReader

logger = logging.getLogger(__name__)


@dataclass
class Chunk:
    id: str
    text: str
    page_start: int
    page_end: int


def _clean(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n\n", text)
    return text.strip()


def load_pdf_pages(path: str) -> List[tuple[int, str]]:
    reader = PdfReader(path)
    pages = []
    for i, page in enumerate(reader.pages):
        try:
            txt = page.extract_text() or ""
        except Exception as e:
            logger.warning("Failed to extract page %d: %s", i, e)
            txt = ""
        pages.append((i + 1, _clean(txt)))
    return pages


def chunk_pages(
    pages: List[tuple[int, str]],
    chunk_size: int = 1000,
    overlap: int = 150,
    max_chunks: int | None = None,
) -> List[Chunk]:
    """Word-based chunking with overlap, preserving page provenance."""
    chunks: List[Chunk] = []

    # Concatenate but track page boundaries by word index
    words: list[str] = []
    word_pages: list[int] = []
    for pno, txt in pages:
        if not txt:
            continue
        for w in txt.split():
            words.append(w)
            word_pages.append(pno)

    step = max(chunk_size - overlap, 1)
    idx = 0
    cid = 0
    while idx < len(words):
        end = min(idx + chunk_size, len(words))
        slice_words = words[idx:end]
        text = " ".join(slice_words)
        if text.strip():
            chunks.append(
                Chunk(
                    id=f"chunk_{cid:06d}",
                    text=text,
                    page_start=word_pages[idx],
                    page_end=word_pages[end - 1],
                )
            )
            cid += 1
            if max_chunks and cid >= max_chunks:
                break
        idx += step
    logger.info("Created %d chunks", len(chunks))
    return chunks


def parse_and_chunk(
    path: str, chunk_size: int = 1000, overlap: int = 150, max_chunks: int | None = None
) -> List[Chunk]:
    pages = load_pdf_pages(path)
    return chunk_pages(pages, chunk_size, overlap, max_chunks)
