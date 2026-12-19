"""Tests for the embedders. No model is downloaded and no API is called."""

import json

import httpx
import numpy as np
import pytest

from rag.config import Settings
from rag.embed import OpenAIEmbedder, make_embedder, mean_pool


def make_client(*responses: httpx.Response) -> tuple[OpenAIEmbedder, list[dict], list[float]]:
    bodies: list[dict] = []
    sleeps: list[float] = []
    queue = iter(responses)

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer fake"
        bodies.append(json.loads(request.content))
        return next(queue)

    http = httpx.Client(transport=httpx.MockTransport(handler))
    return OpenAIEmbedder("fake", http, sleeps.append, batch_size=2), bodies, sleeps


def reply(*vectors: list[float]) -> httpx.Response:
    data = [{"index": i, "embedding": v} for i, v in enumerate(vectors)]
    return httpx.Response(200, json={"data": data[::-1]})


def test_mean_pool_ignores_padding_and_normalizes() -> None:
    hidden = np.array([[[3.0, 0.0], [3.0, 8.0], [99.0, 99.0]]])
    pooled = mean_pool(hidden, np.array([[1, 1, 0]]))
    np.testing.assert_allclose(pooled, [[0.6, 0.8]], rtol=1e-6)


def test_openai_batches_keep_the_input_order() -> None:
    client, bodies, _ = make_client(reply([2, 0], [0, 2]), reply([3, 4]))
    vectors = client.embed(["a", "b", "c"])
    np.testing.assert_allclose(vectors, [[1, 0], [0, 1], [0.6, 0.8]], rtol=1e-6)
    assert [body["input"] for body in bodies] == [["a", "b"], ["c"]]


def test_openai_retries_rate_limits() -> None:
    client, _, sleeps = make_client(httpx.Response(429), reply([1, 0]))
    assert client.embed(["a"]).shape == (1, 2)
    assert sleeps == [1.0]


def test_openai_errors_are_raised_without_the_key() -> None:
    client, _, sleeps = make_client(httpx.Response(401))
    with pytest.raises(httpx.HTTPStatusError) as error:
        client.embed(["a"])
    assert sleeps == []
    assert "fake" not in str(error.value)


def test_openai_backend_needs_a_key() -> None:
    settings = Settings(_env_file=None, embedding_backend="openai", openai_api_key=None)
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        make_embedder(settings)
