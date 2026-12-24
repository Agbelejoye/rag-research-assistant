"""One interface over the Claude, OpenAI, OpenRouter and Mock language models, with a disk cache."""

import hashlib
import html
import json
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

import anthropic
import httpx

from rag.config import Settings

JsonSchema = dict[str, Any]

MAX_OUTPUT_TOKENS = 16000
OPENAI_URL = "https://api.openai.com/v1"
OPENROUTER_URL = "https://openrouter.ai/api/v1"
FREE_ROUTER = "openrouter/free"
MAX_ATTEMPTS = 4
MAX_RETRY_WAIT_SECONDS = 30.0


class LLMError(RuntimeError):
    """Raised when a model returns no usable answer."""


class RateLimitError(LLMError):
    """Raised when the provider still refuses requests after waiting, such as a daily limit."""


class LLM(Protocol):
    """A model that answers with JSON matching a schema."""

    name: str

    def complete(self, system: str, prompt: str, schema: JsonSchema) -> str:
        """Return the model's JSON reply as text."""
        ...


class ClaudeLLM:
    """Claude through the Anthropic SDK, with structured output.

    Paid: only used when LLM_PROVIDER=anthropic. The SDK retries rate limits and
    server errors itself. If Claude declines a request, the API retries it on a
    fallback model it picks.
    """

    def __init__(
        self, model: str, client: anthropic.Anthropic | None = None, effort: str = "medium"
    ) -> None:
        self.name = f"anthropic:{model}"
        self._model = model
        self._effort = effort
        self._client = client or anthropic.Anthropic(max_retries=MAX_ATTEMPTS)

    def complete(self, system: str, prompt: str, schema: JsonSchema) -> str:
        """Ask Claude for a JSON reply."""
        response = self._client.beta.messages.create(
            model=self._model,
            max_tokens=MAX_OUTPUT_TOKENS,
            system=system,
            messages=[{"role": "user", "content": prompt}],
            output_config={
                "effort": self._effort,
                "format": {"type": "json_schema", "schema": schema},
            },
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        if response.stop_reason == "refusal":
            raise LLMError("The model declined to answer")
        if response.stop_reason == "max_tokens":
            raise LLMError("The answer was cut off at the token limit")
        texts = [block.text for block in response.content if block.type == "text"]
        if not texts:
            raise LLMError("The model returned no text")
        return texts[-1]


class OpenAILLM:
    """Any OpenAI-compatible chat completions API, asked for JSON matching a schema.

    Used for OpenAI (paid, LLM_PROVIDER=openai) and OpenRouter's free models
    (LLM_PROVIDER=openrouter).
    """

    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str = OPENAI_URL,
        provider: str = "openai",
        http: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.name = f"{provider}:{model}"
        self._model = model
        self._url = f"{base_url.rstrip('/')}/chat/completions"
        self._headers = {"Authorization": f"Bearer {api_key}"}
        self._http = http or httpx.Client(timeout=120)
        self._sleep = sleep

    def complete(self, system: str, prompt: str, schema: JsonSchema) -> str:
        """Ask the model for a JSON reply, retrying rate limits and server errors."""
        # Not every model honours response_format, so the schema is also spelled out.
        instructions = (
            f"{system}\n\nReply with only a JSON object that matches this JSON schema:\n"
            f"{json.dumps(schema)}"
        )
        body = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": instructions},
                {"role": "user", "content": prompt},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "answer", "schema": schema, "strict": True},
            },
        }
        response = self._post(body)
        data = response.json()
        if "error" in data:
            raise LLMError(f"{self.name} returned an error: {_error_message(data)}")
        message = data["choices"][0]["message"]
        if message.get("refusal") or not message.get("content"):
            raise LLMError(f"{self.name} returned no answer")
        return extract_json(str(message["content"]))

    def _post(self, body: dict[str, Any]) -> httpx.Response:
        for attempt in range(MAX_ATTEMPTS):
            response = self._http.post(self._url, json=body, headers=self._headers)
            if response.status_code != 429 and response.status_code < 500:
                break
            if attempt < MAX_ATTEMPTS - 1:
                self._sleep(_retry_wait(response, attempt))
        if response.status_code == 429:
            raise RateLimitError(
                f"{self.name} is rate limited. Free models allow only a few requests a minute "
                "and a daily total; wait and try again."
            )
        if response.is_error:
            raise LLMError(
                f"{self.name} failed with HTTP {response.status_code}: "
                f"{_error_message(_json_or_empty(response))}"
            )
        return response


def is_free_model(model: str) -> bool:
    """True for OpenRouter's free router and for model IDs ending in ":free"."""
    return model == FREE_ROUTER or model.endswith(":free")


def extract_json(text: str) -> str:
    """Return the JSON object in a reply, even if the model wrapped it in prose or a code block."""
    text = text.strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end < start:
        return text
    return text[start : end + 1]


def _retry_wait(response: httpx.Response, attempt: int) -> float:
    try:
        wait = float(response.headers.get("retry-after", ""))
    except ValueError:
        wait = 2.0**attempt
    return min(max(wait, 0.0), MAX_RETRY_WAIT_SECONDS)


def _json_or_empty(response: httpx.Response) -> dict[str, Any]:
    try:
        data = response.json()
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def _error_message(data: dict[str, Any]) -> str:
    error = data.get("error")
    if isinstance(error, dict):
        return str(error.get("message", "unknown error"))[:200]
    return str(error or "unknown error")[:200]


class MockLLM:
    """Free and offline: answers with the passage sentences that share most words with the question.

    It only shows that the pipeline works. It does not understand the question.
    """

    name = "mock"

    def complete(self, system: str, prompt: str, schema: JsonSchema) -> str:
        """Build an extractive JSON answer from the numbered passages in the prompt."""
        question = _words(prompt.split("<passages>")[0])
        scored = [
            (len(question & _words(sentence)), number, sentence)
            for number, text in re.findall(
                r'<passage number="(\d+)"[^>]*>(.*?)</passage>', prompt, re.S
            )
            for sentence in re.split(r"(?<=[.!?])\s+", text.strip())
        ]
        best: list[tuple[int, str, str]] = []
        for item in sorted(scored, key=lambda item: (-item[0], int(item[1]))):
            # Overlapping chunks repeat sentences, sometimes cut off at the chunk boundary.
            if item[0] >= 2 and not any(item[2] in b or b in item[2] for _, _, b in best):
                best.append(item)
        best = best[:2]
        if not best:
            reply = {"answer": "", "cited_passages": [], "confidence": "low", "not_in_corpus": True}
        else:
            answer = " ".join(
                f"{html.unescape(sentence)} [{number}]" for _, number, sentence in best
            )
            cited = sorted({int(number) for _, number, _ in best})
            reply = {
                "answer": answer,
                "cited_passages": cited,
                "confidence": "low",
                "not_in_corpus": False,
            }
        return json.dumps(reply)


class CachedLLM:
    """Store replies on disk, so repeating a question costs nothing."""

    def __init__(self, llm: LLM, cache_dir: Path) -> None:
        self.name = llm.name
        self._llm = llm
        self._dir = cache_dir

    def complete(self, system: str, prompt: str, schema: JsonSchema) -> str:
        """Return the cached reply, or ask the model and cache its reply."""
        key = json.dumps([self.name, system, prompt, schema], sort_keys=True)
        path = self._dir / f"{hashlib.sha256(key.encode()).hexdigest()}.json"
        if path.exists():
            return path.read_text(encoding="utf-8")
        reply = self._llm.complete(system, prompt, schema)
        try:
            json.loads(reply)
        except ValueError:
            return reply  # not cached, so that asking again can get a usable reply
        self._dir.mkdir(parents=True, exist_ok=True)
        path.write_text(reply, encoding="utf-8")
        return reply


def make_llm(settings: Settings, cache_dir: Path | None = None) -> LLM:
    """Create the model chosen in the settings, cached on disk if `cache_dir` is given."""
    llm: LLM
    if settings.llm_provider == "mock":
        return MockLLM()
    if settings.llm_provider == "anthropic":
        if settings.anthropic_api_key is None:
            raise ValueError("LLM_PROVIDER=anthropic needs ANTHROPIC_API_KEY to be set")
        # Pass the key and server explicitly: the SDK itself only reads real environment
        # variables, not .env, and could otherwise pick up another tool's ANTHROPIC_BASE_URL.
        client = anthropic.Anthropic(
            api_key=settings.anthropic_api_key.get_secret_value(),
            base_url=settings.anthropic_endpoint or "https://api.anthropic.com",
            max_retries=MAX_ATTEMPTS,
        )
        llm = ClaudeLLM(settings.anthropic_model, client)
    elif settings.llm_provider == "openrouter":
        if settings.openrouter_api_key is None:
            raise ValueError("LLM_PROVIDER=openrouter needs OPENROUTER_API_KEY to be set")
        if not is_free_model(settings.openrouter_model):
            raise ValueError(
                f"OPENROUTER_MODEL={settings.openrouter_model} is not free. Use "
                f'"{FREE_ROUTER}" or a model ID ending in ":free".'
            )
        llm = OpenAILLM(
            settings.openrouter_api_key.get_secret_value(),
            settings.openrouter_model,
            base_url=OPENROUTER_URL,
            provider="openrouter",
        )
    else:
        if settings.openai_api_key is None:
            raise ValueError("LLM_PROVIDER=openai needs OPENAI_API_KEY to be set")
        llm = OpenAILLM(settings.openai_api_key.get_secret_value(), settings.openai_model)
    return CachedLLM(llm, cache_dir) if cache_dir else llm


def _words(text: str) -> set[str]:
    return {word for word in re.findall(r"[a-z0-9]{4,}", text.lower())}
