"""Tests for the chunkers."""

from collections.abc import Callable

import pytest

from rag.chunk import chunk_paper, windows
from rag.models import Paper
from rag.sections import Section, Word


def make_section(title: str, start: int, count: int, page: int) -> Section:
    return Section(title, [Word(f"w{n}", page) for n in range(start, start + count)])


def one_token(word: str) -> int:
    return 1


def test_windows_overlap_and_cover_everything() -> None:
    assert list(windows([1] * 10, 4, 1, budget=99)) == [(0, 4), (3, 7), (6, 10)]
    assert list(windows([1] * 3, 4, 1, budget=99)) == [(0, 3)]
    assert list(windows([], 4, 1, budget=99)) == []


def test_windows_stay_within_the_token_budget() -> None:
    costs = [1, 1, 5, 5, 1, 1, 1, 20, 1]
    spans = list(windows(costs, 4, 2, budget=10))
    assert spans == [(0, 3), (2, 4), (3, 7), (5, 7), (6, 7), (7, 8), (8, 9)]


@pytest.mark.parametrize("overlap", [-1, 4, 5])
def test_invalid_overlap_is_rejected(overlap: int) -> None:
    with pytest.raises(ValueError, match="overlap"):
        list(windows([1] * 10, 4, overlap, budget=99))


def test_chunks_fit_the_model_limit(make_paper: Callable[..., Paper]) -> None:
    sections = [make_section("Intro", 0, 100, page=1)]
    chunks = chunk_paper(make_paper(), sections, "fixed", lambda _: 3, max_tokens=32)
    assert [c.n_tokens for c in chunks[:2]] == [32, 32]
    assert max(c.n_tokens for c in chunks) <= 32


def test_fixed_chunks_cross_sections_and_record_pages(make_paper: Callable[..., Paper]) -> None:
    sections = [make_section("Intro", 0, 5, page=1), make_section("Methods", 5, 5, page=2)]
    chunks = chunk_paper(make_paper(), sections, "fixed", one_token, size=6, overlap=2)
    assert [c.text for c in chunks] == ["w0 w1 w2 w3 w4 w5", "w4 w5 w6 w7 w8 w9"]
    assert (chunks[0].section, chunks[0].page_start, chunks[0].page_end) == ("Intro", 1, 2)


def test_section_chunks_stay_inside_sections(make_paper: Callable[..., Paper]) -> None:
    sections = [make_section("Intro", 0, 5, page=1), make_section("Methods", 5, 5, page=2)]
    chunks = chunk_paper(make_paper(), sections, "section", one_token, size=4, overlap=1)
    assert [(c.section, c.text) for c in chunks] == [
        ("Intro", "w0 w1 w2 w3"),
        ("Intro", "w3 w4"),
        ("Methods", "w5 w6 w7 w8"),
        ("Methods", "w8 w9"),
    ]
    assert len({c.chunk_id for c in chunks}) == 4
