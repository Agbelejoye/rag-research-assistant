"""Command line interface: `rag search`, `rag download` and `rag chunk`."""

import argparse
import logging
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
from rag.chunk import DEFAULT_OVERLAP, DEFAULT_SIZE, model_token_counter
from rag.ingest import ingest

MANIFEST = Path("data/papers.jsonl")
PDF_DIR = Path("data/raw/pdf")
CHUNK_DIR = Path("data/processed")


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
