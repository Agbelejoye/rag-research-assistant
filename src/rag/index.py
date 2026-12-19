"""Build, save and search the dense (FAISS) and keyword (BM25) indexes of a chunk set."""

import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from rag.embed import Embedder, Vectors
from rag.ingest import load_chunks
from rag.models import Chunk

Mode = Literal["dense", "bm25", "hybrid"]
MODES: tuple[Mode, ...] = ("dense", "bm25", "hybrid")

# Standard constant for reciprocal rank fusion (Cormack et al., 2009).
RRF_K = 60
CANDIDATES = 50

_VECTORS_FILE = "dense.faiss"
_META_FILE = "meta.json"
_STOPWORDS = frozenset(
    "a an and are as at be been by can do does for from has have how in is it its of on or "
    "that the their these this those to was were what when where which who why will with".split()
)


class IndexMismatchError(RuntimeError):
    """Raised when a saved index is missing or was built from other chunks or another model."""


@dataclass(frozen=True)
class SearchResult:
    """A retrieved chunk. Scores are only comparable within one search mode."""

    chunk: Chunk
    score: float


class SearchIndex:
    """Dense, keyword and hybrid search over one chunk set."""

    def __init__(self, chunks: list[Chunk], vectors: faiss.Index, embedder: Embedder) -> None:
        self.chunks = chunks
        self._vectors = vectors
        self._embedder = embedder
        self._bm25 = BM25Okapi([keywords(chunk.text) for chunk in chunks])

    def search(self, query: str, k: int = 5, mode: Mode = "hybrid") -> list[SearchResult]:
        """Return the `k` best chunks for a query, best first."""
        if k < 1:
            raise ValueError("k must be at least 1")
        if mode == "dense":
            ranked = self._dense(query, k)
        elif mode == "bm25":
            ranked = self._keyword(query, k)
        else:
            depth = max(k, CANDIDATES)
            rankings = [self._dense(query, depth), self._keyword(query, depth)]
            ranked = fuse_rankings([[i for i, _ in ranking] for ranking in rankings])[:k]
        return [SearchResult(self.chunks[i], score) for i, score in ranked]

    def _dense(self, query: str, k: int) -> list[tuple[int, float]]:
        scores, ids = self._vectors.search(self._embedder.embed([query]), min(k, len(self.chunks)))
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0], strict=True)]

    def _keyword(self, query: str, k: int) -> list[tuple[int, float]]:
        scores = self._bm25.get_scores(keywords(query))
        best = np.argsort(-scores, kind="stable")[:k]
        return [(int(i), float(scores[i])) for i in best if scores[i] > 0]


def keywords(text: str) -> list[str]:
    """Split text into lower-case keywords. "high-resolution" counts as two words."""
    return [word for word in re.findall(r"[^\W_]+", text.lower()) if word not in _STOPWORDS]


def fuse_rankings(rankings: Sequence[Sequence[int]], k: int = RRF_K) -> list[tuple[int, float]]:
    """Combine rankings with reciprocal rank fusion: each adds 1 / (k + rank) to an item."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1 / (k + rank)
    return sorted(scores.items(), key=lambda pair: -pair[1])


def build_index(chunk_file: Path, index_dir: Path, embedder: Embedder) -> int:
    """Embed a chunk file, save the vectors with FAISS and return the number of chunks."""
    chunks = load_chunks(chunk_file)
    if not chunks:
        raise ValueError(f"{chunk_file} has no chunks")
    vectors = _flat_index(embedder.embed([chunk.text for chunk in chunks]))
    index_dir.mkdir(parents=True, exist_ok=True)
    faiss.write_index(vectors, str(index_dir / _VECTORS_FILE))
    meta = json.dumps(_fingerprint(chunk_file, embedder), indent=2)
    (index_dir / _META_FILE).write_text(meta + "\n", encoding="utf-8")
    return len(chunks)


def load_index(chunk_file: Path, index_dir: Path, embedder: Embedder) -> SearchIndex:
    """Load saved vectors and rebuild the BM25 index, which is quick to recompute."""
    meta_file = index_dir / _META_FILE
    if not meta_file.exists() or not chunk_file.exists():
        raise IndexMismatchError(f"No index in {index_dir}. Run `rag chunk`, then `rag index`.")
    if json.loads(meta_file.read_text(encoding="utf-8")) != _fingerprint(chunk_file, embedder):
        raise IndexMismatchError(
            f"{index_dir} was built from other chunks or another model. Run `rag index` again."
        )
    vectors = faiss.read_index(str(index_dir / _VECTORS_FILE))
    return SearchIndex(load_chunks(chunk_file), vectors, embedder)


def _flat_index(vectors: Vectors) -> faiss.Index:
    # Exact search takes milliseconds at this size, so an approximate index is not worth it.
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


def _fingerprint(chunk_file: Path, embedder: Embedder) -> dict[str, str]:
    digest = hashlib.sha256(chunk_file.read_bytes()).hexdigest()
    return {"embedder": embedder.name, "chunks_sha256": digest}
