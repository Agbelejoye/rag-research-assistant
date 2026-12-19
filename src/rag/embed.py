"""Turn text into unit-length vectors, locally or with the OpenAI API."""

import time
from collections.abc import Callable, Sequence
from typing import Protocol

import httpx
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from numpy.typing import NDArray
from tokenizers import Tokenizer

from rag.chunk import EMBEDDING_MODEL, MAX_TOKENS
from rag.config import Settings

Vectors = NDArray[np.float32]

# Pinned so that stored vectors always match the model that embeds the queries.
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
OPENAI_URL = "https://api.openai.com/v1/embeddings"
OPENAI_MODEL = "text-embedding-3-small"
MAX_ATTEMPTS = 4


class Embedder(Protocol):
    """Anything that maps texts to unit-length vectors."""

    name: str

    def embed(self, texts: Sequence[str]) -> Vectors:
        """Return one unit-length row per text."""
        ...


class LocalEmbedder:
    """all-MiniLM-L6-v2 from sentence-transformers, run with ONNX Runtime on the CPU.

    Uses the ONNX export published with the model, because PyTorch no longer supports
    Intel Macs. The first use downloads the model (about 90 MB) from the Hugging Face Hub.
    """

    def __init__(self, batch_size: int = 32) -> None:
        self.name = f"{EMBEDDING_MODEL}@{MODEL_REVISION[:7]}"
        self._batch_size = batch_size
        self._tokenizer = Tokenizer.from_file(_model_file("tokenizer.json"))
        self._tokenizer.enable_truncation(MAX_TOKENS)
        self._tokenizer.enable_padding()
        self._session = ort.InferenceSession(
            _model_file("onnx/model.onnx"), providers=["CPUExecutionProvider"]
        )

    def embed(self, texts: Sequence[str]) -> Vectors:
        """Embed texts, batching similar lengths together to avoid wasted padding."""
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        batches = [
            self._embed_batch([texts[i] for i in order[start : start + self._batch_size]])
            for start in range(0, len(order), self._batch_size)
        ]
        stacked = np.concatenate(batches)
        vectors = np.empty_like(stacked)
        vectors[order] = stacked
        return vectors

    def _embed_batch(self, texts: list[str]) -> Vectors:
        encodings = self._tokenizer.encode_batch(texts)
        ids = np.array([e.ids for e in encodings], dtype=np.int64)
        mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)
        inputs = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
        hidden = np.asarray(self._session.run(None, inputs)[0])
        return mean_pool(hidden, mask)


class OpenAIEmbedder:
    """OpenAI embeddings. Paid, so only used when EMBEDDING_BACKEND=openai."""

    def __init__(
        self,
        api_key: str,
        http: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
        batch_size: int = 128,
    ) -> None:
        self.name = OPENAI_MODEL
        self._headers = {"Authorization": f"Bearer {api_key}"}
        self._http = http or httpx.Client(timeout=60)
        self._sleep = sleep
        self._batch_size = batch_size

    def embed(self, texts: Sequence[str]) -> Vectors:
        """Embed texts in batches, in order."""
        rows: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            rows += self._request(list(texts[start : start + self._batch_size]))
        return normalize(np.array(rows, dtype=np.float32))

    def _request(self, texts: list[str]) -> list[list[float]]:
        body = {"model": OPENAI_MODEL, "input": texts}
        for attempt in range(MAX_ATTEMPTS):
            response = self._http.post(OPENAI_URL, json=body, headers=self._headers)
            if response.status_code != 429 and response.status_code < 500:
                break
            if attempt < MAX_ATTEMPTS - 1:
                self._sleep(2.0**attempt)
        response.raise_for_status()
        data = sorted(response.json()["data"], key=lambda item: item["index"])
        return [item["embedding"] for item in data]


def make_embedder(settings: Settings) -> Embedder:
    """Create the embedder chosen in the settings."""
    if settings.embedding_backend == "sentence-transformers":
        return LocalEmbedder()
    if settings.openai_api_key is None:
        raise ValueError("EMBEDDING_BACKEND=openai needs OPENAI_API_KEY to be set")
    return OpenAIEmbedder(settings.openai_api_key.get_secret_value())


def mean_pool(hidden: NDArray[np.floating], mask: NDArray[np.int64]) -> Vectors:
    """Average the token vectors of each text, ignoring padding, and normalize."""
    weights = mask[:, :, None].astype(np.float32)
    totals = (hidden * weights).sum(axis=1)
    return normalize(totals / np.maximum(weights.sum(axis=1), 1.0))


def normalize(vectors: NDArray[np.floating]) -> Vectors:
    """Scale each row to unit length, so that the inner product is the cosine similarity."""
    lengths = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return (vectors / np.maximum(lengths, 1e-12)).astype(np.float32)


def _model_file(name: str) -> str:
    return hf_hub_download(EMBEDDING_MODEL, name, revision=MODEL_REVISION)
