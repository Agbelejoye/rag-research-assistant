"""Split a cleaned paper into sections, keeping the page of every word."""

import re
from collections import Counter
from dataclasses import dataclass, field
from itertools import groupby

from rag.clean import join_hyphenated, word_key

FRONT_MATTER = "Front matter"
MIN_SECTION_WORDS = 20
_MAX_HEADING_WORDS = 10
_NAMED_HEADINGS = {
    "abstract", "introduction", "background", "related work", "related works",
    "materials and methods", "methods", "methodology", "method", "experiments",
    "results", "results and discussion", "discussion", "conclusion", "conclusions",
    "limitations", "future work", "acknowledgment", "acknowledgments", "acknowledgement",
    "acknowledgements", "reference", "references", "bibliography", "literature cited", "appendix",
    "data availability", "supplementary material", "author contributions", "funding",
}  # fmt: skip
_REFERENCE_HEADINGS = {"reference", "references", "bibliography", "literature cited"}
_YEAR = re.compile(r"\b(?:19|20)\d\d[a-z]?\b")
_FIRST_REFERENCE = re.compile(r"^(?:\[1\]|1\.)\s")
# Publication years per word. Reference lists score above 0.015 and other text below 0.009.
_REFERENCE_YEAR_SHARE = 0.01
_MIN_PAGE_WORDS = 50
_MAX_WORD_LENGTH = 100
_MAX_SYMBOL_RUN = 7
_ARABIC = re.compile(r"^(\d{1,2})((?:\.\d{1,2}){0,3})\.?\s+(\S.*)$")
_ROMAN = re.compile(r"^([IVX]{1,5})\.\s+(\S.*)$")
_APPENDIX = re.compile(r"^(?:Appendix|APPENDIX|Appendices|APPENDICES)\b[^,;]*$")
_SMALL_CAPS_GAP = re.compile(r"\b([A-Z]) (?=[A-Z]{2,})")


@dataclass
class Word:
    """A word and the 1-based PDF page it came from."""

    text: str
    page: int


@dataclass
class Section:
    """A titled run of words."""

    title: str
    words: list[Word] = field(default_factory=list)


def split_sections(pages: list[list[str]]) -> list[Section]:
    """Split cleaned page lines into sections, leaving out the reference list."""
    vocabulary = Counter(word_key(w) for page in pages for line in page for w in line.split())
    sections = [Section(FRONT_MATTER)]
    last_number = 0
    in_references = False
    for page_number, lines in enumerate(pages, start=1):
        # Many papers continue with an untitled appendix on the page after the references, and
        # a few start the list at the top of a page without a heading.
        if in_references and _is_prose_page(lines):
            in_references = False
            sections.append(Section("Appendix"))
        elif lines and _FIRST_REFERENCE.match(lines[0]) and _year_share(lines) > 0.02:
            in_references = True
        for line in lines:
            heading = find_heading(line, last_number)
            if heading is not None:
                title, number = heading
                last_number = number or last_number
                in_references = title.lower() in _REFERENCE_HEADINGS
                sections.append(Section(title))
            elif in_references:
                # Appendices often follow the references. Only explicit "Appendix" lines count,
                # because "A. Smith" and "A survey of" also start lines in a reference list.
                if _APPENDIX.match(line) and len(line.split()) <= _MAX_HEADING_WORDS:
                    in_references = False
                    sections.append(Section(line))
            else:
                _append_line(sections[-1].words, line, page_number, vocabulary)
    for section in sections:
        section.words = _drop_noise(section.words)
    return _merge_short(sections)


def _drop_noise(words: list[Word]) -> list[Word]:
    """Remove figure and equation debris.

    Map symbols and dotted leaders extract as long runs of one character, and some
    equations as a "<latexit" tag followed by kilobytes of base64.
    """
    kept: list[Word] = []
    for characters, group in groupby(words, key=lambda word: frozenset(word.text)):
        run = list(group)
        if len(characters) > 1 or len(run) <= _MAX_SYMBOL_RUN:
            kept += [word for word in run if not _is_embedded_data(word.text)]
    return kept


def _is_embedded_data(word: str) -> bool:
    is_link = "://" in word or "www." in word
    return "latexit" in word or (len(word) > _MAX_WORD_LENGTH and not is_link)


def _year_share(lines: list[str]) -> float:
    text = " ".join(lines)
    return len(_YEAR.findall(text)) / max(len(text.split()), 1)


def _is_prose_page(lines: list[str]) -> bool:
    n_words = sum(len(line.split()) for line in lines)
    return n_words >= _MIN_PAGE_WORDS and _year_share(lines) < _REFERENCE_YEAR_SHARE


def find_heading(line: str, last_number: int) -> tuple[str, int | None] | None:
    """Return (title, top-level number) if a line looks like a section heading.

    Numbered headings must continue the numbering, which rejects most table rows
    and numbered list items.
    """
    named = line.rstrip(".:").strip()
    if line[0].isupper() and _SMALL_CAPS_GAP.sub(r"\1", named).lower() in _NAMED_HEADINGS:
        return _tidy(named), None
    if match := _ARABIC.match(line):
        number, title = int(match.group(1)), match.group(3)
        is_subsection = bool(match.group(2))
        allowed = {last_number, last_number + 1} if is_subsection else {last_number + 1}
    elif match := _ROMAN.match(line):
        number, title = _roman_value(match.group(1)), match.group(2)
        allowed = {last_number + 1}
    else:
        return None
    if number not in allowed or not _is_title(title):
        return None
    return _tidy(title), number


def _is_title(text: str) -> bool:
    words = text.split()
    return (
        len(words) <= _MAX_HEADING_WORDS
        and text[0].isupper()
        and len(words[0]) + len(words) > 2
        and not text.endswith((".", ",", ";", "-"))
        and not re.search(r"[=@%“”\"]|\d{2,}", text)
        and sum(c.isalpha() or c == " " for c in text) >= 0.85 * len(text)
    )


def _tidy(title: str) -> str:
    title = _SMALL_CAPS_GAP.sub(r"\1", title).rstrip(".:").strip()
    return title.capitalize() if title.isupper() else title


def _roman_value(numeral: str) -> int:
    values = [{"I": 1, "V": 5, "X": 10}[c] for c in numeral]
    following = [*values[1:], 0]
    return sum(-v if v < after else v for v, after in zip(values, following, strict=True))


def _append_line(words: list[Word], line: str, page: int, vocabulary: Counter[str]) -> None:
    tokens = line.split()
    previous = words[-1] if words else None
    if (
        previous is not None
        and len(previous.text) > 2
        and previous.text.endswith("-")
        and previous.text[-2].isalpha()
        and tokens[0][0].islower()
    ):
        previous.text = join_hyphenated(previous.text, tokens.pop(0), vocabulary)
    words.extend(Word(token, page) for token in tokens)


def _merge_short(sections: list[Section]) -> list[Section]:
    """Fold very short sections, usually false headings, into the one before."""
    merged: list[Section] = []
    for section in sections:
        if not section.words:
            continue
        if merged and len(section.words) < MIN_SECTION_WORDS:
            page = section.words[0].page
            merged[-1].words += [Word(w, page) for w in section.title.split()] + section.words
        else:
            merged.append(section)
    return merged
