"""Split papers into overlapping passages."""

from collections.abc import Callable, Iterator, Sequence
from functools import cache
from typing import Literal

from tokenizers import Tokenizer

from rag.models import Chunk, Paper
from rag.sections import Section, Word

Strategy = Literal["fixed", "section"]
STRATEGIES: tuple[Strategy, ...] = ("fixed", "section")

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
# The model ignores everything after 256 tokens, two of which are the [CLS] and [SEP] markers.
MAX_TOKENS = 256
SPECIAL_TOKENS = 2
DEFAULT_SIZE = 150
DEFAULT_OVERLAP = 30

TokenCounter = Callable[[str], int]


def model_token_counter(model: str = EMBEDDING_MODEL) -> TokenCounter:
    """Return a function that counts a word's tokens with the embedding model's tokenizer.

    The tokenizer splits on whitespace first, so word counts add up to the passage count.
    The first call downloads the tokenizer (under 1 MB) from the Hugging Face Hub.
    """
    tokenizer = Tokenizer.from_pretrained(model)
    tokenizer.no_truncation()
    tokenizer.no_padding()

    @cache
    def count(word: str) -> int:
        return len(tokenizer.encode(word, add_special_tokens=False).ids)

    return count


def chunk_paper(
    paper: Paper,
    sections: list[Section],
    strategy: Strategy,
    count_tokens: TokenCounter,
    size: int = DEFAULT_SIZE,
    overlap: int = DEFAULT_OVERLAP,
    max_tokens: int = MAX_TOKENS,
) -> list[Chunk]:
    """Split a paper into chunks of at most `size` words and `max_tokens` model tokens.

    "fixed" slides one window over the whole paper. "section" never lets a chunk
    cross a section boundary.
    """
    labelled = [(section.title, word) for section in sections for word in section.words]
    if strategy == "fixed":
        groups = [labelled]
    else:
        groups = [[(section.title, word) for word in section.words] for section in sections]
    chunks: list[Chunk] = []
    for group in groups:
        costs = [count_tokens(word.text) for _, word in group]
        for start, end in windows(costs, size, overlap, max_tokens - SPECIAL_TOKENS):
            n_tokens = sum(costs[start:end]) + SPECIAL_TOKENS
            chunks.append(_make_chunk(paper, strategy, len(chunks), group[start:end], n_tokens))
    return chunks


def windows(
    costs: Sequence[int], size: int, overlap: int, budget: int
) -> Iterator[tuple[int, int]]:
    """Yield overlapping (start, end) spans of at most `size` items costing at most `budget`.

    A span cut short by the budget gets a proportionally smaller overlap. A single item
    over the budget still gets its own span, so nothing is dropped.
    """
    if not 0 <= overlap < size:
        raise ValueError("overlap must be at least 0 and smaller than size")
    start = 0
    while start < len(costs):
        end, spent = start + 1, costs[start]
        while end < len(costs) and end - start < size and spent + costs[end] <= budget:
            spent += costs[end]
            end += 1
        yield start, end
        if end == len(costs):
            return
        start = end - (end - start) * overlap // size


def _make_chunk(
    paper: Paper, strategy: Strategy, index: int, words: list[tuple[str, Word]], n_tokens: int
) -> Chunk:
    return Chunk(
        chunk_id=f"{paper.arxiv_id}v{paper.version}:{strategy}:{index}",
        arxiv_id=paper.arxiv_id,
        title=paper.title,
        authors=paper.authors,
        year=paper.year,
        url=paper.url,
        section=words[0][0],
        page_start=words[0][1].page,
        page_end=words[-1][1].page,
        n_words=len(words),
        n_tokens=n_tokens,
        text=" ".join(word.text for _, word in words),
    )
