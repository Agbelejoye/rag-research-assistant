"""Command line interface: corpus building, search, answers and evaluation."""

import argparse
import json
import logging
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

from rag.answer import answer_question, to_json
from rag.arxiv import (
    DEFAULT_QUERIES,
    ArxivClient,
    download_papers,
    load_manifest,
    merge_results,
    save_manifest,
)
from rag.chunk import DEFAULT_OVERLAP, DEFAULT_SIZE, STRATEGIES, Strategy, model_token_counter
from rag.config import Settings
from rag.drafts import draft_questions, pick_passages, unanswerable_drafts
from rag.embed import make_embedder
from rag.evaluate import (
    AnswerResult,
    GoldenItem,
    evaluate_answer,
    evaluate_answers,
    evaluate_retrieval,
    load_golden,
    save_golden,
    save_results,
    summarize_answers,
)
from rag.index import MODES, IndexMismatchError, SearchIndex, build_index, load_index
from rag.ingest import ingest, load_chunks
from rag.llm import LLMError, make_llm

MANIFEST = Path("data/papers.jsonl")
PDF_DIR = Path("data/raw/pdf")
CHUNK_DIR = Path("data/processed")
INDEX_DIR = Path("data/index")
CACHE_DIR = Path("data/cache/llm")
EVAL_DIR = Path("eval")
DRAFT_FILE = EVAL_DIR / "golden_draft.jsonl"
RESULTS_DIR = EVAL_DIR / "results"
# Evaluation sends many requests, so it only runs on free providers.
FREE_PROVIDERS = ("mock", "openrouter")
PREVIEW_CHARACTERS = 300


def main(argv: Sequence[str] | None = None) -> int:
    """Run a command and return the process exit code."""
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    logging.getLogger("pypdf").setLevel(logging.CRITICAL)
    return args.run(args)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rag", description="RAG research assistant")
    commands = parser.add_subparsers(required=True)

    search = commands.add_parser("search", help="choose papers and replace data/papers.jsonl")
    search.add_argument("--limit", type=int, default=200)
    search.set_defaults(run=_search)

    download = commands.add_parser("download", help="download the PDFs of the chosen papers")
    download.set_defaults(run=_download)

    chunk = commands.add_parser("chunk", help="extract, clean and chunk the PDFs")
    chunk.add_argument("--size", type=int, default=DEFAULT_SIZE, help="maximum words per chunk")
    chunk.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP, help="shared words")
    chunk.set_defaults(run=_chunk)

    index = commands.add_parser("index", help="embed both chunk sets and save the indexes")
    index.set_defaults(run=_index)

    query = commands.add_parser("query", help="find the passages that best match a question")
    query.add_argument("text")
    query.add_argument("--mode", choices=MODES, default="hybrid")
    query.add_argument("--strategy", choices=STRATEGIES, default="section", help="chunk set")
    query.add_argument("-k", type=int, default=5, help="number of passages")
    query.set_defaults(run=_query)

    ask = commands.add_parser("ask", help="answer a question with citations (LLM_PROVIDER)")
    ask.add_argument("text")
    ask.add_argument("--strategy", choices=STRATEGIES, default="section", help="chunk set")
    ask.add_argument("-k", type=int, default=5, help="number of passages to read")
    ask.add_argument("--json", action="store_true", help="print the answer as JSON")
    ask.set_defaults(run=_ask)

    draft = commands.add_parser("eval-draft", help="draft evaluation questions for review")
    draft.add_argument("--papers", type=int, default=40, help="papers to draw passages from")
    draft.add_argument("--out", type=Path, default=DRAFT_FILE)
    draft.add_argument("--force", action="store_true", help="replace an existing file")
    draft.set_defaults(run=_eval_draft)

    retrieval = commands.add_parser("eval-retrieval", help="recall@5 and MRR@10 for every setup")
    retrieval.add_argument("--golden", type=Path, default=DRAFT_FILE)
    retrieval.set_defaults(run=_eval_retrieval)

    answers = commands.add_parser("eval-answers", help="grade answers with a free model")
    answers.add_argument("--golden", type=Path, default=DRAFT_FILE)
    answers.add_argument("--strategy", choices=STRATEGIES, default="section", help="chunk set")
    answers.add_argument("--limit", type=int, help="grade only the first N questions")
    answers.set_defaults(run=_eval_answers)
    return parser


def _search(args: argparse.Namespace) -> int:
    client = ArxivClient()
    results = [client.search(query, args.limit) for query in DEFAULT_QUERIES]
    papers = merge_results(results, args.limit)
    save_manifest(papers, MANIFEST)
    print(f"Saved {len(papers)} papers to {MANIFEST}")
    return 0


def _download(args: argparse.Namespace) -> int:
    failed = download_papers(ArxivClient(), load_manifest(MANIFEST), PDF_DIR)
    print(f"Failed: {', '.join(failed)}" if failed else "All papers downloaded")
    return 1 if failed else 0


def _chunk(args: argparse.Namespace) -> int:
    papers = load_manifest(MANIFEST)
    report = ingest(papers, PDF_DIR, CHUNK_DIR, model_token_counter(), args.size, args.overlap)
    print(f"Papers: {report.papers}")
    for strategy, count in report.chunks.items():
        print(f"Chunks ({strategy}): {count}")
    for label in ("missing", "unreadable", "duplicates"):
        ids = getattr(report, label)
        print(f"{label.capitalize()}: {len(ids)} {' '.join(ids)}".rstrip())
    return 0


def _index(args: argparse.Namespace) -> int:
    embedder = make_embedder(Settings())
    for strategy in STRATEGIES:
        started = time.perf_counter()
        count = build_index(_chunk_file(strategy), INDEX_DIR / strategy, embedder)
        print(f"Indexed {count} chunks ({strategy}) in {time.perf_counter() - started:.0f} s")
    return 0


def _query(args: argparse.Namespace) -> int:
    index = _load(Settings(), args.strategy)
    if index is None:
        return 1
    for rank, result in enumerate(index.search(args.text, args.k, args.mode), start=1):
        chunk = result.chunk
        print(f"{rank}. {chunk.title} ({chunk.year}), p. {chunk.page_start}, {chunk.section}")
        print(f"   {chunk.url}  score {result.score:.3f}")
        print(f"   {chunk.text[:PREVIEW_CHARACTERS]}\n")
    return 0


def _ask(args: argparse.Namespace) -> int:
    settings = Settings()
    index = _load(settings, args.strategy)
    if index is None:
        return 1
    llm = make_llm(settings, CACHE_DIR)
    try:
        answer = answer_question(
            args.text, index, llm, args.k, min_relevance=settings.min_relevance
        )
    except LLMError as error:
        print(error, file=sys.stderr)
        return 1
    if args.json:
        print(to_json(answer))
        return 0
    print(answer.answer)
    if not answer.not_in_corpus:
        print(f"\nConfidence: {answer.confidence} ({answer.model})")
        for citation in answer.citations:
            print(f"{citation.marker} {citation.title}, {citation.section}. {citation.url}")
    return 0


def _eval_draft(args: argparse.Namespace) -> int:
    settings = Settings()
    if not _is_free(settings):
        return 1
    if args.out.exists() and not args.force:
        print(f"{args.out} exists; pass --force to replace it", file=sys.stderr)
        return 1
    passages = pick_passages(load_chunks(_chunk_file("section")), args.papers)
    items = draft_questions(passages, make_llm(settings, CACHE_DIR))
    items += unanswerable_drafts()
    save_golden(items, args.out)
    print(f"Wrote {len(items)} draft questions to {args.out}. Review every one before use.")
    return 0


def _eval_retrieval(args: argparse.Namespace) -> int:
    settings = Settings()
    items = load_golden(args.golden)
    rows = []
    for strategy in STRATEGIES:
        index = _load(settings, strategy)
        if index is None:
            return 1
        for mode in MODES:
            scores = evaluate_retrieval(index, items, mode)
            rows.append({"strategy": strategy, "mode": mode, **asdict(scores)})
    print(f"Questions with sources: {rows[0]['questions']} ({args.golden})\n")
    print("| Chunks | Search | Recall@5 | MRR@10 | Paper recall@5 |")
    print("|---|---|---|---|---|")
    for row in rows:
        print(
            f"| {row['strategy']} | {row['mode']} | {row['recall_at_5']:.2f} | "
            f"{row['mrr_at_10']:.2f} | {row['paper_recall_at_5']:.2f} |"
        )
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "retrieval.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    return 0


def _eval_answers(args: argparse.Namespace) -> int:
    settings = Settings()
    if not _is_free(settings):
        return 1
    index = _load(settings, args.strategy)
    if index is None:
        return 1
    llm = make_llm(settings, CACHE_DIR)
    items = load_golden(args.golden)[: args.limit]

    def grade(item: GoldenItem) -> AnswerResult:
        return evaluate_answer(item, index, llm, llm, min_relevance=settings.min_relevance)

    results = evaluate_answers(items, grade)
    save_results(results, RESULTS_DIR / "answers.jsonl")
    summary = summarize_answers(results)
    (RESULTS_DIR / "answers_summary.json").write_text(
        json.dumps({"model": llm.name, **summary}, indent=2) + "\n", encoding="utf-8"
    )
    for name, value in summary.items():
        shown = "n/a" if value is None else (f"{value:.2f}" if isinstance(value, float) else value)
        print(f"{name}: {shown}")
    return 0


def _is_free(settings: Settings) -> bool:
    if settings.llm_provider in FREE_PROVIDERS:
        return True
    print(
        f"Evaluation only runs with {' or '.join(FREE_PROVIDERS)}, so it never spends money. "
        f"LLM_PROVIDER is {settings.llm_provider}.",
        file=sys.stderr,
    )
    return False


def _load(settings: Settings, strategy: Strategy) -> SearchIndex | None:
    try:
        return load_index(_chunk_file(strategy), INDEX_DIR / strategy, make_embedder(settings))
    except IndexMismatchError as error:
        print(error, file=sys.stderr)
        return None


def _chunk_file(strategy: Strategy) -> Path:
    return CHUNK_DIR / f"chunks_{strategy}.parquet"
