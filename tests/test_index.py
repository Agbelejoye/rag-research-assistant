"""Tests for the indexes and retrieval, with a fake embedder."""

from collections.abc import Callable
from pathlib import Path

import pytest

from rag import cli
from rag.embed import Embedder
from rag.index import (
    MODES,
    IndexMismatchError,
    Mode,
    build_index,
    fuse_rankings,
    keywords,
    load_index,
)
from rag.ingest import save_chunks
from rag.models import Chunk, Paper

TEXTS = (
    "wheat yield prediction from satellite images",
    "weed detection in cotton with drones",
    "soil moisture sensors for irrigation",
    "counting apples in orchards",
    "disease classification of tomato leaves",
)


@pytest.fixture
def chunk_file(tmp_path: Path, make_paper: Callable[..., Paper]) -> Path:
    paper = make_paper()
    chunks = [
        Chunk(
            chunk_id=str(number),
            **paper.model_dump(include={"arxiv_id", "title", "authors", "year", "url"}),
            section="Results",
            page_start=number,
            page_end=number,
            n_words=len(text.split()),
            n_tokens=9,
            text=text,
        )
        for number, text in enumerate(TEXTS, start=1)
    ]
    path = tmp_path / "data/processed/chunks_section.parquet"
    save_chunks(chunks, path)
    save_chunks(chunks, path.with_name("chunks_fixed.parquet"))
    return path


def test_keywords_split_hyphens_and_drop_stopwords() -> None:
    assert keywords("What is the High-Resolution NDVI_map?") == [
        "high",
        "resolution",
        "ndvi",
        "map",
    ]


def test_fusion_rewards_items_found_by_both_rankings() -> None:
    fused = fuse_rankings([[1, 2, 3], [4, 2]], k=60)
    assert [item for item, _ in fused] == [2, 1, 4, 3]
    assert fused[0][1] == pytest.approx(2 / 62)


@pytest.mark.parametrize("mode", MODES)
def test_saved_index_finds_the_right_chunk(
    mode: Mode, tmp_path: Path, chunk_file: Path, embedder: Embedder
) -> None:
    assert build_index(chunk_file, tmp_path / "index", embedder) == len(TEXTS)
    index = load_index(chunk_file, tmp_path / "index", embedder)
    results = index.search("how are drones used for weed detection", k=2, mode=mode)
    assert results[0].chunk.text == TEXTS[1]
    assert len(index.search("drones", k=99, mode=mode)) <= len(TEXTS)


def test_keyword_search_returns_nothing_without_a_match(
    tmp_path: Path, chunk_file: Path, embedder: Embedder
) -> None:
    build_index(chunk_file, tmp_path / "index", embedder)
    index = load_index(chunk_file, tmp_path / "index", embedder)
    assert index.search("zebra", mode="bm25") == []
    with pytest.raises(ValueError, match="at least 1"):
        index.search("drones", k=0)


def test_missing_or_outdated_index_is_rejected(
    tmp_path: Path, chunk_file: Path, embedder: Embedder
) -> None:
    with pytest.raises(IndexMismatchError, match="No index"):
        load_index(chunk_file, tmp_path / "index", embedder)
    build_index(chunk_file, tmp_path / "index", embedder)
    save_chunks([], chunk_file)
    with pytest.raises(IndexMismatchError, match="other chunks"):
        load_index(chunk_file, tmp_path / "index", embedder)


def test_index_and_query_commands(
    tmp_path: Path,
    chunk_file: Path,
    embedder: Embedder,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "make_embedder", lambda _: embedder)
    assert cli.main(["query", "weeds"]) == 1
    assert "rag index" in capsys.readouterr().err
    assert cli.main(["index"]) == 0
    assert cli.main(["query", "weed detection in cotton", "-k", "1"]) == 0
    output = capsys.readouterr().out
    assert "Indexed 5 chunks (section)" in output
    assert "1. Counting Cotton (2024), p. 2, Results" in output
