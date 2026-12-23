"""Tests for the language model providers. Paid APIs are faked; nothing leaves the machine."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from rag.config import Settings
from rag.llm import CachedLLM, ClaudeLLM, LLMError, MockLLM, OpenAILLM, make_llm

SCHEMA = {"type": "object"}


class FakeMessages:
    def __init__(self, response: SimpleNamespace) -> None:
        self.response = response
        self.calls: list[dict[str, Any]] = []

    def create(self, **params: Any) -> SimpleNamespace:  # noqa: ANN401
        self.calls.append(params)
        return self.response


def claude(stop_reason: str = "end_turn", *texts: str) -> tuple[ClaudeLLM, FakeMessages]:
    content = [SimpleNamespace(type="thinking")] + [
        SimpleNamespace(type="text", text=t) for t in texts
    ]
    messages = FakeMessages(SimpleNamespace(stop_reason=stop_reason, content=content))
    client = SimpleNamespace(beta=SimpleNamespace(messages=messages))
    return ClaudeLLM("claude-opus-5-5", client), messages  # type: ignore[arg-type]


def test_claude_request_uses_structured_output_and_fallbacks() -> None:
    llm, messages = claude("end_turn", '{"a": 1}')
    assert llm.complete("system", "prompt", SCHEMA) == '{"a": 1}'
    [call] = messages.calls
    assert call["model"] == "claude-opus-5-5"
    assert call["system"] == "system"
    assert call["messages"] == [{"role": "user", "content": "prompt"}]
    assert call["output_config"] == {
        "effort": "medium",
        "format": {"type": "json_schema", "schema": SCHEMA},
    }
    assert call["fallbacks"] == "default"
    assert "thinking" not in call and "temperature" not in call


@pytest.mark.parametrize(
    ("stop_reason", "texts", "message"),
    [("refusal", (), "declined"), ("max_tokens", ("{",), "cut off"), ("end_turn", (), "no text")],
)
def test_claude_unusable_replies_raise(
    stop_reason: str, texts: tuple[str, ...], message: str
) -> None:
    llm, _ = claude(stop_reason, *texts)
    with pytest.raises(LLMError, match=message):
        llm.complete("system", "prompt", SCHEMA)


def openai_client(*responses: httpx.Response) -> tuple[OpenAILLM, list[dict], list[float]]:
    bodies: list[dict] = []
    sleeps: list[float] = []
    queue = iter(responses)

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer fake"
        bodies.append(json.loads(request.content))
        return next(queue)

    http = httpx.Client(transport=httpx.MockTransport(handler))
    return OpenAILLM("fake", "gpt-test", http, sleeps.append), bodies, sleeps


def chat_reply(content: str | None, refusal: str | None = None) -> httpx.Response:
    message = {"content": content, "refusal": refusal}
    return httpx.Response(200, json={"choices": [{"message": message}]})


def test_openai_retries_and_sends_a_strict_schema() -> None:
    llm, bodies, sleeps = openai_client(httpx.Response(503), chat_reply('{"a": 1}'))
    assert llm.complete("system", "prompt", SCHEMA) == '{"a": 1}'
    assert sleeps == [1.0]
    assert bodies[0]["response_format"]["json_schema"] == {
        "name": "answer",
        "schema": SCHEMA,
        "strict": True,
    }
    assert [m["role"] for m in bodies[0]["messages"]] == ["system", "user"]


def test_openai_refusals_and_errors_raise() -> None:
    llm, _, _ = openai_client(chat_reply(None, refusal="no"))
    with pytest.raises(LLMError):
        llm.complete("system", "prompt", SCHEMA)
    llm, _, _ = openai_client(httpx.Response(401))
    with pytest.raises(httpx.HTTPStatusError):
        llm.complete("system", "prompt", SCHEMA)


def test_mock_cites_the_passage_that_matches_the_question() -> None:
    prompt = (
        "Question: Which sensor measures canopy height?\n\n<passages>\n"
        '<passage number="1" paper="A" page="1" section="S">Soil is wet.</passage>\n'
        '<passage number="2" paper="B" page="4" section="S">We fly drones. '
        "A LiDAR sensor measures canopy height well.</passage>\n"
        '<passage number="3" paper="B" page="4" section="S">A LiDAR sensor measures canopy '
        "height well. Canopy height &amp; sensor data.</passage>\n"
        '<passage number="4" paper="C" page="1" section="S">sensor measures canopy height '
        "well.</passage>\n</passages>"
    )
    reply = json.loads(MockLLM().complete("system", prompt, SCHEMA))
    assert reply["answer"] == (
        "A LiDAR sensor measures canopy height well. [2] Canopy height & sensor data. [3]"
    )
    assert reply["cited_passages"] == [2, 3]
    assert reply["not_in_corpus"] is False


def test_cache_returns_the_stored_reply(tmp_path: Path) -> None:
    llm, messages = claude("end_turn", '{"a": 1}')
    cached = CachedLLM(llm, tmp_path)
    assert cached.complete("s", "p", SCHEMA) == cached.complete("s", "p", SCHEMA) == '{"a": 1}'
    assert cached.complete("s", "other", SCHEMA) == '{"a": 1}'
    assert len(messages.calls) == 2


def test_make_llm_defaults_to_the_free_mock(tmp_path: Path) -> None:
    assert make_llm(Settings(_env_file=None, llm_provider="mock"), tmp_path).name == "mock"
    settings = Settings(_env_file=None, llm_provider="openai", openai_api_key=None)
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        make_llm(settings)
    assert Settings(_env_file=None).anthropic_model == "claude-opus-5-5"


def test_claude_uses_the_key_and_endpoint_from_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://wrong.example")
    settings = Settings(
        _env_file=None,
        llm_provider="anthropic",
        anthropic_api_key="fake-key",
        anthropic_endpoint="https://router.example",
    )
    llm = make_llm(settings)
    client = llm._client  # type: ignore[attr-defined]
    assert client.api_key == "fake-key"
    assert str(client.base_url).startswith("https://router.example")
    default = make_llm(Settings(_env_file=None, llm_provider="anthropic", anthropic_api_key="k"))
    assert str(default._client.base_url).startswith("https://api.anthropic.com")  # type: ignore[attr-defined]
    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
        make_llm(Settings(_env_file=None, llm_provider="anthropic", anthropic_api_key=None))
