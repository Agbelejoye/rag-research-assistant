"""Command line interface: search, download, chunk, index and query."""

import argparse
import logging
import sys
import time
from collections.abc import Sequence
from pathlib import Path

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
from rag.embed import make_embedder
from rag.index import MODES, IndexMismatchError, build_index, load_index
from rag.ingest import ingest

MANIFEST = Path("data/papers.jsonl")
PDF_DIR = Path("data/raw/pdf")
CHUNK_DIR = Path("data/processed")
INDEX_DIR = Path("data/index")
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
    embedder = make_embedder(Settings())
    try:
        index = load_index(_chunk_file(args.strategy), INDEX_DIR / args.strategy, embedder)
    except IndexMismatchError as error:
        print(error, file=sys.stderr)
        return 1
    for rank, result in enumerate(index.search(args.text, args.k, args.mode), start=1):
        chunk = result.chunk
        print(f"{rank}. {chunk.title} ({chunk.year}), p. {chunk.page_start}, {chunk.section}")
        print(f"   {chunk.url}  score {result.score:.3f}")
        print(f"   {chunk.text[:PREVIEW_CHARACTERS]}\n")
    return 0


def _chunk_file(strategy: Strategy) -> Path:
    return CHUNK_DIR / f"chunks_{strategy}.parquet"
