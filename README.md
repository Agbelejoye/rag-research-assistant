# RAG Research Assistant

Question answering over research papers with hybrid retrieval (FAISS + BM25), cited answers and measured quality.

**Status:** in development. Ingestion is done (Milestone 1); embeddings and search are next. See [ROADMAP.md](ROADMAP.md).

## Setup

Requires [uv](https://docs.astral.sh/uv/), which installs Python 3.11 if needed.

```bash
uv sync
cp .env.example .env
```

The defaults use a mock LLM and local embeddings, so no API key is needed. Never commit `.env`.

## Build the corpus

```bash
uv run rag download   # fetch the PDFs listed in data/papers.jsonl
uv run rag chunk      # write data/processed/chunks_fixed.parquet and chunks_section.parquet
```

The download makes one request every three seconds, as arXiv asks, and skips files it already has.
`rag search` chooses a new set of papers and replaces `data/papers.jsonl`.

Text is extracted with pypdf, falling back to PDFium for papers where pypdf loses the spaces
between words. Reference lists, running headers and page numbers are removed. Two chunk sets are
built for comparison: `fixed` slides one window over the whole paper, and `section` never crosses a
section boundary. Chunks hold at most 150 words and 256 tokens, the input limit of
all-MiniLM-L6-v2, with an overlap of up to 30 words.

| Corpus, December 2026 | Count |
|---|---|
| Papers selected | 200 |
| Papers ingested | 198 |
| PDFs not available (HTTP 404 from arXiv) | 2 |
| Unreadable or duplicate PDFs | 0 |
| Chunks, `fixed` | 10,474 |
| Chunks, `section` | 11,185 |
| Chunks over the 256-token limit | 0 |

## Checks

```bash
uv run ruff check .
uv run pytest -q
```

## Layout

| Path | Contents |
|---|---|
| `src/rag/` | Application code |
| `tests/` | Tests (no paid API calls) |
| `data/` | Local papers and indexes, not committed |
| `notebooks/` | Exploration |

## Results

No measurements yet. Retrieval and answer metrics will be added in Milestone 4.

## License

[MIT](LICENSE)
