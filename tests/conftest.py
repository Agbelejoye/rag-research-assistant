"""Shared test helpers."""

from collections.abc import Callable

import pytest

from rag.models import Paper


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
