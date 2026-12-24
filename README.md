# RAG Research Assistant

Question answering over research papers with hybrid retrieval (FAISS + BM25), cited answers and measured quality.

**Status:** in development. Ingestion, search and cited answers are built (Milestones 1 to 3); evaluation is next. See [ROADMAP.md](ROADMAP.md).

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

## Search

```bash
uv run rag index                                       # embed both chunk sets into data/index/
uv run rag query "How are drones used to count plants?"
```

`rag query` takes `--mode hybrid|dense|bm25`, `--strategy section|fixed` and `-k`.

- **Dense:** all-MiniLM-L6-v2 embeddings (384 dimensions) in an exact FAISS index. The model runs
  locally from its official ONNX export, because PyTorch no longer supports Intel Macs. The first
  use downloads about 90 MB.
- **Keyword:** BM25, rebuilt from the chunks in about a second when an index is loaded.
- **Hybrid:** reciprocal rank fusion of the top 50 results of each.

Setting `EMBEDDING_BACKEND=openai` uses `text-embedding-3-small` instead, which is paid and needs
`OPENAI_API_KEY`. It is covered by offline tests only and has not been run against the real API.

| Index | Chunks | FAISS file | Build time |
|---|---|---|---|
| `fixed` | 10,474 | 16 MB | 322 s |
| `section` | 11,185 | 17 MB | 330 s |

Measured on a 2.8 GHz quad-core Intel Core i7. A hybrid query takes about 25 ms once the index is
loaded. Retrieval quality has not been measured yet; that is Milestone 4.

## Ask

```bash
uv run rag ask "How is LiDAR used to estimate plant height?"
uv run rag ask "What is the SICKLE dataset?" --json
```

`rag ask` retrieves five passages with hybrid search and returns an answer, its citations as
`[arXiv id, page]`, a confidence level and a "not in corpus" flag. If even the closest passage has a
cosine similarity below 0.45 (`MIN_RELEVANCE`), it answers "not in corpus" without calling a model.
In a spot check, off-topic questions scored 0.26 to 0.43 and on-topic ones 0.60 to 0.81; Milestone
4 will measure this properly.

`LLM_PROVIDER` chooses the model:

| Provider | Cost | Notes |
|---|---|---|
| `mock` (default) | Free, offline | Quotes the passage sentences that share most words with the question. It shows that the pipeline works, not answer quality. |
| `openrouter` | Free | OpenRouter's free models (`OPENROUTER_MODEL`, default `openrouter/free`, which picks an available free model). Needs `OPENROUTER_API_KEY`. Only `openrouter/free` or model IDs ending in `:free` are accepted, so it cannot spend money. Free models have low rate limits and may follow the answer format less reliably. |
| `anthropic` | Paid | Claude (`ANTHROPIC_MODEL`, default `claude-opus-5-5`) with structured output. Needs `ANTHROPIC_API_KEY`. |
| `openai` | Paid | `OPENAI_MODEL` (default `gpt-5-mini`) with a strict JSON schema. Needs `OPENAI_API_KEY`. |

Replies are cached in `data/cache/llm/`, so asking the same question again is free. The Claude, OpenAI and
OpenRouter providers are covered by offline tests with faked responses and have not yet been run
against the real APIs.

## Evaluate

Evaluation questions live in `eval/` as JSON Lines, one question per line:

```json
{"id": "q-001", "question": "...", "answerable": true,
 "sources": [{"arxiv_id": "2312.00069", "pages": [3, 4]}],
 "reference_answer": "...", "status": "reviewed", "notes": ""}
```

`answerable: false` marks a question the papers should not answer. `pages: []` accepts any page
of the paper. `status` is `draft` until a person has checked the question, answer and pages.

```bash
uv run rag eval-draft --papers 40   # draft questions from random passages (free model)
uv run rag eval-retrieval           # recall@5, MRR@10 for both chunk sets and all search modes
uv run rag eval-answers --limit 10  # answer and grade questions (free model)
```

- **Retrieval**: recall@5 counts a question as found when a passage from a source page is in
  the top 5; MRR@10 is the mean of 1 / rank of the first such passage. Paper recall@5 only
  requires the right paper.
- **Answers**: the share of answerable questions answered and of unanswerable ones refused,
  citation precision (the share of cited papers that are source papers), and two grades from a
  model judge: faithfulness to the retrieved passages and correctness against the reference
  answer.
- Evaluation runs only with `mock` or `openrouter`, so it never spends money. Replies are
  cached in `data/cache/llm/`, and a run stops cleanly, keeping its results, when the free
  daily limit is reached. Results go to `eval/results/` (not committed).
- `eval/offtopic_candidates.md` lists papers that may be off topic, for review.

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

**Preliminary.** These numbers come from the DRAFT question set (`eval/golden_draft.jsonl`):
questions a free model wrote from single passages, not yet reviewed by a person. Questions
written from a passage share its wording, which favours keyword search and makes answers easy,
so treat these as a smoke test, not as the final results.

Retrieval, 35 answerable draft questions (measured 2026-12-24):

| Chunks | Search | Recall@5 | MRR@10 | Paper recall@5 |
|---|---|---|---|---|
| fixed | dense | 0.71 | 0.62 | 0.86 |
| fixed | bm25 | 0.86 | 0.83 | 0.94 |
| fixed | hybrid | 0.94 | 0.75 | 1.00 |
| section | dense | 0.83 | 0.72 | 0.91 |
| section | bm25 | 0.89 | 0.85 | 0.94 |
| section | hybrid | 0.89 | 0.81 | 0.97 |

Answers, 12 answerable and 8 unanswerable draft questions, section chunks, hybrid search,
`openrouter/free` as both answerer and judge (measured 2026-12-24):

| Metric | Score |
|---|---|
| Answerable questions answered | 12 / 12 |
| Unanswerable questions refused | 8 / 8 |
| Citation precision | 0.96 |
| Faithfulness (judge) | 0.96 |
| Correctness (judge) | 1.00 |

The final numbers will come from the reviewed question set.

## License

[MIT](LICENSE)
