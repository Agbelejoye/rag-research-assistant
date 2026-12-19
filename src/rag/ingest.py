"""Turn downloaded PDFs into chunk tables."""

import hashlib
import logging
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pypdfium2 as pdfium
from pypdf import PdfReader

from rag.chunk import DEFAULT_OVERLAP, DEFAULT_SIZE, STRATEGIES, TokenCounter, chunk_paper
from rag.clean import clean_pages
from rag.models import Chunk, Paper
from rag.sections import Section, split_sections

MIN_PAPER_WORDS = 300
# pypdf loses the spaces in some PDFs, which shows up as impossibly long words.
MAX_GLUED_SHARE = 0.0005
_GLUED_WORD = re.compile(r"[A-Za-z]{2}[A-Za-z,.;()]{24,}")

CHUNK_SCHEMA = pa.schema(
    [
        ("chunk_id", pa.string()),
        ("arxiv_id", pa.string()),
        ("title", pa.string()),
        ("authors", pa.list_(pa.string())),
        ("year", pa.int32()),
        ("url", pa.string()),
        ("section", pa.string()),
        ("page_start", pa.int32()),
        ("page_end", pa.int32()),
        ("n_words", pa.int32()),
        ("n_tokens", pa.int32()),
        ("text", pa.string()),
    ]
)

logger = logging.getLogger(__name__)


@dataclass
class IngestReport:
    """Counts of what was ingested and the ids of what was left out."""

    papers: int = 0
    chunks: dict[str, int] = field(default_factory=dict)
    missing: list[str] = field(default_factory=list)
    unreadable: list[str] = field(default_factory=list)
    duplicates: list[str] = field(default_factory=list)


def extract_pages(pdf: Path) -> list[str]:
    """Extract the text of every page of a PDF.

    Uses pypdf, and falls back to PDFium when pypdf runs words together.
    """
    pages = [page.extract_text() for page in PdfReader(pdf).pages]
    if glued_share(pages) <= MAX_GLUED_SHARE:
        return pages
    alternative = _extract_with_pdfium(pdf)
    return alternative if glued_share(alternative) < glued_share(pages) else pages


def glued_share(pages: list[str]) -> float:
    """Return the share of words that look like several words with the spaces missing."""
    words = [word for page in pages for word in page.split()]
    return sum(_GLUED_WORD.fullmatch(word) is not None for word in words) / max(len(words), 1)


def _extract_with_pdfium(pdf: Path) -> list[str]:
    with pdfium.PdfDocument(pdf) as document:
        # PDFium marks a word hyphenated across two lines with U+FFFE instead of a line break.
        return [page.get_textpage().get_text_range().replace("\ufffe", "-\n") for page in document]


def ingest(
    papers: list[Paper],
    pdf_dir: Path,
    out_dir: Path,
    count_tokens: TokenCounter,
    size: int = DEFAULT_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> IngestReport:
    """Extract, clean, de-duplicate and chunk papers into one Parquet file per strategy."""
    report = IngestReport()
    documents = list(_load_documents(papers, pdf_dir, report))
    report.papers = len(documents)
    for strategy in STRATEGIES:
        chunks = [
            chunk
            for paper, sections in documents
            for chunk in chunk_paper(paper, sections, strategy, count_tokens, size, overlap)
        ]
        save_chunks(chunks, out_dir / f"chunks_{strategy}.parquet")
        report.chunks[strategy] = len(chunks)
    return report


def _load_documents(
    papers: list[Paper], pdf_dir: Path, report: IngestReport
) -> Iterator[tuple[Paper, list[Section]]]:
    seen: set[str] = set()
    for paper in papers:
        pdf = pdf_dir / paper.filename
        if not pdf.exists():
            report.missing.append(paper.arxiv_id)
            continue
        try:
            sections = split_sections(clean_pages(extract_pages(pdf)))
        except Exception as error:  # malformed PDFs raise many different exception types
            logger.warning("%s: could not extract text (%s)", paper.arxiv_id, type(error).__name__)
            report.unreadable.append(paper.arxiv_id)
            continue
        if sum(len(section.words) for section in sections) < MIN_PAPER_WORDS:
            report.unreadable.append(paper.arxiv_id)
            continue
        fingerprint = text_fingerprint(sections)
        if fingerprint in seen:
            report.duplicates.append(paper.arxiv_id)
            continue
        seen.add(fingerprint)
        yield paper, sections


def text_fingerprint(sections: list[Section]) -> str:
    """Hash a paper's text, ignoring case, spacing and punctuation."""
    text = "".join(word.text for section in sections for word in section.words)
    return hashlib.sha256(re.sub(r"\W+", "", text.lower()).encode()).hexdigest()


def save_chunks(chunks: list[Chunk], path: Path) -> None:
    """Write chunks to a Parquet file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist([chunk.model_dump() for chunk in chunks], schema=CHUNK_SCHEMA)
    pq.write_table(table, path)


def load_chunks(path: Path) -> list[Chunk]:
    """Read chunks written by `save_chunks`."""
    return [Chunk.model_validate(row) for row in pq.read_table(path).to_pylist()]
