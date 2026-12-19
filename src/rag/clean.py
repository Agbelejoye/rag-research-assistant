"""Clean text extracted from PDF pages."""

import re
import unicodedata
from collections import Counter

# NFKC would also expand ligatures, but it turns "10⁻³" into "10-3", so map them explicitly.
_LIGATURES = str.maketrans(
    {"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl", "ﬅ": "st", "ﬆ": "st", "\u00ad": ""}
)
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f\ud800-\udfff]")
_ARXIV_STAMP = re.compile(r"^arXiv:\S+v\d+\s")
_PAGE_NUMBER = re.compile(r"^(?:page\s+)?\d{1,4}(?:\s*(?:of|/)\s*\d{1,4})?$", re.IGNORECASE)
_MARGIN_LINES = 2
_MIN_REPEATS = 3
_MIN_REPEAT_SHARE = 0.3


def normalize_text(text: str) -> str:
    """Normalize Unicode, expand ligatures and remove control characters."""
    text = unicodedata.normalize("NFC", text).translate(_LIGATURES)
    return _CONTROL.sub("", text.replace("\r", "\n"))


def clean_pages(pages: list[str]) -> list[list[str]]:
    """Return the lines of each page without page numbers, stamps or running headers."""
    lines = [_split_lines(page) for page in pages]
    repeated = _repeated_margins(lines)
    return [_strip_margins(page, repeated) for page in lines]


def _split_lines(page: str) -> list[str]:
    lines = (" ".join(line.split()) for line in normalize_text(page).split("\n"))
    return [line for line in lines if line and not _ARXIV_STAMP.match(line)]


def _margin_indexes(page: list[str]) -> set[int]:
    count = len(page)
    return {*range(min(_MARGIN_LINES, count)), *range(max(count - _MARGIN_LINES, 0), count)}


def _margin_key(line: str) -> str:
    return re.sub(r"\d+", "#", line.lower())


def _repeated_margins(pages: list[list[str]]) -> set[str]:
    counts: Counter[str] = Counter()
    for page in pages:
        counts.update({_margin_key(page[i]) for i in _margin_indexes(page)})
    threshold = max(_MIN_REPEATS, _MIN_REPEAT_SHARE * len(pages))
    return {key for key, count in counts.items() if count >= threshold}


def _strip_margins(page: list[str], repeated: set[str]) -> list[str]:
    margins = _margin_indexes(page)
    return [
        line
        for i, line in enumerate(page)
        if not (i in margins and (_PAGE_NUMBER.match(line) or _margin_key(line) in repeated))
    ]


def join_hyphenated(first: str, second: str, vocabulary: Counter[str]) -> str:
    """Join a word split across lines, keeping the hyphen if the paper writes it that way.

    "agri-" + "culture" becomes "agriculture", but "high-" + "resolution" stays
    "high-resolution" when that form is the more common one elsewhere in the paper.
    """
    hyphenated, joined = first + second, first[:-1] + second
    if vocabulary[word_key(hyphenated)] > vocabulary[word_key(joined)]:
        return hyphenated
    return joined


def word_key(word: str) -> str:
    """Lower-case a word and strip surrounding punctuation, for counting."""
    return word.lower().strip(".,;:()[]{}\"'“”‘’")
