"""Shared test helpers."""

import zlib
from collections.abc import Callable, Sequence

import numpy as np
import pytest

from rag.embed import Vectors, normalize
from rag.models import Paper


class FakeEmbedder:
    """Offline embedder: texts that share words get similar vectors."""

    name = "fake"

    def embed(self, texts: Sequence[str]) -> Vectors:
        vectors = np.zeros((len(texts), 256), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in text.lower().split():
                vectors[row, zlib.crc32(word.encode()) % 256] += 1
        return normalize(vectors)


@pytest.fixture
def embedder() -> FakeEmbedder:
    """Return an embedder that needs no model."""
    return FakeEmbedder()


@pytest.fixture
def make_paper() -> Callable[..., Paper]:
    """Return a factory for paper metadata."""

    def factory(arxiv_id: str = "2401.00001", title: str = "Counting Cotton") -> Paper:
        return Paper(
            arxiv_id=arxiv_id,
            version=2,
            title=title,
            authors=["A. Author"],
            year=2024,
            published="2024-01-01",
            url=f"https://arxiv.org/abs/{arxiv_id}v2",
            pdf_url=f"https://arxiv.org/pdf/{arxiv_id}v2",
            categories=["cs.CV"],
            abstract="An abstract.",
        )

    return factory
