"""Tests for text cleaning."""

from collections import Counter

from rag.clean import clean_pages, join_hyphenated, normalize_text


def test_normalize_expands_ligatures_but_keeps_superscripts() -> None:
    assert normalize_text("ﬁeld eﬃciency 10⁻³ m²\x00") == "field efficiency 10⁻³ m²"


def test_running_headers_page_numbers_and_stamps_are_removed() -> None:
    pages = [
        f"Journal of Crops, page {n}\nUnique sentence {word}.\nMore text {word}.\nEnd {word}.\n{n}"
        for n, word in enumerate(["alpha", "beta", "gamma", "delta"], start=1)
    ]
    pages[0] = "arXiv:2401.00001v2 [cs.CV] 1 Jan 2024\n" + pages[0]
    cleaned = clean_pages(pages)
    assert cleaned[0] == ["Unique sentence alpha.", "More text alpha.", "End alpha."]
    assert cleaned[3] == ["Unique sentence delta.", "More text delta.", "End delta."]


def test_repeated_lines_in_the_body_are_kept() -> None:
    page = "top {0}\nsecond {0}\nsame body line\nlast {0}\nbottom {0}"
    cleaned = clean_pages([page.format(word) for word in ("a", "b", "c", "d")])
    assert all("same body line" in lines for lines in cleaned)


def test_hyphen_is_kept_only_when_the_paper_uses_it() -> None:
    vocabulary = Counter({"high-resolution": 3})
    assert join_hyphenated("high-", "resolution", vocabulary) == "high-resolution"
    assert join_hyphenated("agri-", "culture,", vocabulary) == "agriculture,"
