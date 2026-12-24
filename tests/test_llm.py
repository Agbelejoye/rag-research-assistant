"""Tests for the language model providers. Paid APIs are faked; nothing leaves the machine."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from rag.config import Settings
from rag.llm import (
    OPENROUTER_URL,
    CachedLLM,
    ClaudeLLM,
    LLMError,
    MockLLM,
    OpenAILLM,
    extract_json,
    is_free_model,
    make_llm,
)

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


def openai_client(
    *responses: httpx.Response, base_url: str = "https://api.openai.com/v1"
) -> tuple[OpenAILLM, list[dict], list[float]]:
    bodies: list[dict] = []
    sleeps: list[float] = []
    queue = iter(responses)

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer fake"
        assert str(request.url) == f"{base_url}/chat/completions"
        bodies.append(json.loads(request.content))
        return next(queue)

    http = httpx.Client(transport=httpx.MockTransport(handler))
    llm = OpenAILLM("fake", "gpt-test", base_url, http=http, sleep=sleeps.append)
    return llm, bodies, sleeps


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
    llm, _, _ = openai_client(httpx.Response(401, json={"error": {"message": "bad key"}}))
    with pytest.raises(LLMError, match="HTTP 401: bad key"):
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


def test_openrouter_rate_limits_wait_then_fail_clearly() -> None:
    limited = httpx.Response(429, headers={"retry-after": "120"})
    llm, bodies, sleeps = openai_client(limited, limited, limited, limited, base_url=OPENROUTER_URL)
    with pytest.raises(LLMError, match="rate limited"):
        llm.complete("system", "prompt", SCHEMA)
    assert len(bodies) == 4
    assert sleeps == [30.0, 30.0, 30.0]


def test_errors_in_a_successful_response_raise() -> None:
    llm, _, _ = openai_client(httpx.Response(200, json={"error": {"message": "no free model"}}))
    with pytest.raises(LLMError, match="no free model"):
        llm.complete("system", "prompt", SCHEMA)


def test_json_is_found_inside_prose_or_code_blocks() -> None:
    llm, bodies, _ = openai_client(chat_reply('Sure!\n```json\n{"a": 1}\n```'))
    assert llm.complete("system", "prompt", SCHEMA) == '{"a": 1}'
    assert '{"type": "object"}' in bodies[0]["messages"][0]["content"]
    assert extract_json("no json here") == "no json here"


@pytest.mark.parametrize(
    ("model", "free"),
    [
        ("openrouter/free", True),
        ("meta-llama/llama-3.2-3b-instruct:free", True),
        ("openrouter/auto", False),
        ("anthropic/claude-opus-5-5", False),
        ("free", False),
    ],
)
def test_only_free_models_count_as_free(model: str, free: bool) -> None:
    assert is_free_model(model) is free


def test_openrouter_provider_refuses_paid_models() -> None:
    settings = Settings(_env_file=None, llm_provider="openrouter", openrouter_api_key="k")
    llm = make_llm(settings)
    assert llm.name == "openrouter:openrouter/free"
    assert llm._url == f"{OPENROUTER_URL}/chat/completions"  # type: ignore[attr-defined]
    paid = Settings(
        _env_file=None,
        llm_provider="openrouter",
        openrouter_api_key="k",
        openrouter_model="openai/gpt-5",
    )
    with pytest.raises(ValueError, match="not free"):
        make_llm(paid)
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        make_llm(Settings(_env_file=None, llm_provider="openrouter", openrouter_api_key=None))


def test_cache_skips_replies_that_are_not_json(tmp_path: Path) -> None:
    llm, messages = claude("end_turn", "not json")
    cached = CachedLLM(llm, tmp_path)
    cached.complete("s", "p", SCHEMA)
    cached.complete("s", "p", SCHEMA)
    assert len(messages.calls) == 2 and not any(tmp_path.iterdir())
