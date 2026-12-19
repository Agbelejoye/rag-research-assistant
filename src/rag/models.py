"""Data models shared across the pipeline."""

from pydantic import BaseModel


class Paper(BaseModel):
    """Metadata for one arXiv paper."""

    arxiv_id: str
    version: int
    title: str
    authors: list[str]
    year: int
    published: str
    url: str
    pdf_url: str
    categories: list[str]
    abstract: str

    @property
    def filename(self) -> str:
        """Local PDF file name (old-style ids contain a slash)."""
        return f"{self.arxiv_id.replace('/', '_')}v{self.version}.pdf"


class Chunk(BaseModel):
    """A passage of a paper with the metadata needed to cite it."""

    chunk_id: str
    arxiv_id: str
    title: str
    authors: list[str]
    year: int
    url: str
    section: str
    page_start: int
    page_end: int
    n_words: int
    n_tokens: int
    text: str
