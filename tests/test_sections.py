"""Tests for section detection."""

import pytest

from rag.sections import find_heading, split_sections

BODY = " ".join(["word"] * 30)


@pytest.mark.parametrize(
    ("line", "last", "expected"),
    [
        ("1 Introduction", 0, ("Introduction", 1)),
        ("2. Materials and Methods", 1, ("Materials and Methods", 2)),
        ("3.2 Study Area", 3, ("Study Area", 3)),
        ("IV. R ESULTS", 3, ("Results", 4)),
        ("REFERENCES", 5, ("References", None)),
        ("Abstract", 0, ("Abstract", None)),
    ],
)
def test_headings_are_found(line: str, last: int, expected: tuple[str, int | None]) -> None:
    assert find_heading(line, last) == expected


@pytest.mark.parametrize(
    ("line", "last"),
    [
        ("7 Wheat", 1),
        ("2 Wheat 0.91 0.88", 1),
        ("2 fields were surveyed", 1),
        ("2 We flew the drone over the field.", 1),
        ("The results and discussion follow", 1),
        ("results", 1),
        ("Results show that yield increased", 1),
    ],
)
def test_ordinary_lines_are_not_headings(line: str, last: int) -> None:
    assert find_heading(line, last) is None


def test_references_are_dropped_but_appendix_is_kept() -> None:
    pages = [
        ["A Title", BODY, "1 Introduction", BODY],
        [
            "References",
            "[1] Smith. A paper.",
            "A. Jones and",
            "A survey of crops",
            "Appendix A Details",
            BODY,
        ],
    ]
    sections = split_sections(pages)
    assert [s.title for s in sections] == ["Front matter", "Introduction", "Appendix A Details"]
    assert all({"Smith.", "Jones", "survey"}.isdisjoint(w.text for w in s.words) for s in sections)


def test_words_keep_their_page_and_join_across_pages() -> None:
    [section] = split_sections([[BODY + " agri-"], ["culture is here"]])
    assert [(w.text, w.page) for w in section.words[-3:]] == [
        ("agriculture", 1),
        ("is", 2),
        ("here", 2),
    ]


def test_short_sections_are_merged_without_losing_text() -> None:
    [section] = split_sections([["Title", BODY, "1 Wheat", "few words"]])
    assert [w.text for w in section.words[-3:]] == ["Wheat", "few", "words"]
