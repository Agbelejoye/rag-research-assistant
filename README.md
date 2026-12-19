# RAG Research Assistant

Question answering over research papers with hybrid retrieval (FAISS + BM25), cited answers and measured quality.

**Status:** in development. The project setup is done; ingestion is next. See [ROADMAP.md](ROADMAP.md).

## Setup

Requires [uv](https://docs.astral.sh/uv/), which installs Python 3.11 if needed.

```bash
uv sync
cp .env.example .env
```

The defaults use a mock LLM and local embeddings, so no API key is needed. Never commit `.env`.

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
