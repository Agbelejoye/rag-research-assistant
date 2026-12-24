# Roadmap: RAG Research Assistant

**Goal:** a question-answering assistant over a corpus of research papers that retrieves the right passages, answers with citations, and proves its quality with measured retrieval and answer metrics.
**Language:** Python 3.11
**Stack:** sentence-transformers (all-MiniLM-L6-v2) or OpenAI embeddings, FAISS, rank-bm25, Pydantic, FastAPI, Streamlit, pytest, ruff, Docker, GitHub Actions. LLM: Claude or OpenAI API behind one interface, plus a mock for tests.
**Corpus:** open-access papers on precision agriculture, UAV imagery and remote sensing (arXiv API), plus your own open-access papers. Store only papers you are allowed to redistribute; otherwise store download scripts, not PDFs.
**Repo:** github.com/Agbelejoye/rag-research-assistant

## Milestone 0: Setup (day 1)
- [x] Project layout (`src/rag/`, `tests/`, `data/`, `notebooks/`), `pyproject.toml`, ruff, pytest
- [x] `.env.example`, `.gitignore`, MIT license, short README
- [x] GitHub Actions: lint and tests on every push
- [x] First commit and push

## Milestone 1: Ingestion (days 2-3)
- [x] Download 100 to 300 papers via the arXiv API with metadata (title, authors, year, url)
- [x] PDF-to-text extraction (pypdf), cleaning, de-duplication
- [x] Chunking: fixed-size with overlap and section-aware; save chunks with metadata as Parquet
- [x] Unit tests for chunker and cleaner

## Milestone 2: Embeddings and index (days 3-4)
- [x] Embed chunks with a sentence-transformers model (free, local, run with ONNX Runtime); optional OpenAI embeddings behind a flag
- [x] FAISS index build and load; BM25 index for keyword search
- [x] Hybrid retrieval (dense + BM25 with reciprocal rank fusion)

## Milestone 3: Generation with citations (days 5-6)
- [ ] Prompt that answers only from retrieved passages and cites [paper, page] (written and tested with Mock; check with a real model)
- [x] Structured output with Pydantic (answer, citations, confidence, "not in corpus" flag)
- [x] LLM interface with Claude, OpenAI and Mock providers; retries and caching

## Milestone 4: Evaluation (days 7-9)
- [ ] Golden set: 40 to 60 questions written by you with the correct source passages (harness and a draft set to edit are ready)
- [ ] Retrieval metrics: recall@5, MRR@10; compare chunk sizes and dense vs hybrid in a table
- [ ] Answer metrics: faithfulness and correctness via LLM-as-judge (use project 02 once ready)
- [ ] Report the best configuration and the numbers in the README

## Milestone 5: Serve and deploy (days 10-12)
- [ ] FastAPI `/ask` and `/search` endpoints with tests
- [ ] Streamlit chat UI showing answer, citations and retrieved passages
- [ ] Dockerfile and docker-compose; CI builds the image
- [ ] Optional deploy: Azure Container Apps or Hugging Face Spaces (free tier)

## Milestone 6: Portfolio polish (days 13-14)
- [ ] README: architecture diagram, results table, demo GIF, how to run
- [ ] Add the project to agbelejoye.github.io and to the CV with measured numbers

## CV bullet to fill in when done
Built a hybrid RAG assistant over N research papers (FAISS + BM25, FastAPI, Streamlit, Docker); raised recall@5 from X to Y and reached Z% judged faithfulness on a 50-question golden set.
