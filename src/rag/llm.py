"""One interface over the Claude, OpenAI and Mock language models, with a disk cache."""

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
OPENAI_URL = "https://api.openai.com/v1/chat/completions"
MAX_ATTEMPTS = 4


class LLMError(RuntimeError):
    """Raised when a model returns no usable answer."""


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
    """OpenAI chat completions with a strict JSON schema. Paid: LLM_PROVIDER=openai."""

    def __init__(
        self,
        api_key: str,
        model: str,
        http: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.name = f"openai:{model}"
        self._model = model
        self._headers = {"Authorization": f"Bearer {api_key}"}
        self._http = http or httpx.Client(timeout=120)
        self._sleep = sleep

    def complete(self, system: str, prompt: str, schema: JsonSchema) -> str:
        """Ask the model for a JSON reply, retrying rate limits and server errors."""
        body = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "answer", "schema": schema, "strict": True},
            },
        }
        for attempt in range(MAX_ATTEMPTS):
            response = self._http.post(OPENAI_URL, json=body, headers=self._headers)
            if response.status_code != 429 and response.status_code < 500:
                break
            if attempt < MAX_ATTEMPTS - 1:
                self._sleep(2.0**attempt)
        response.raise_for_status()
        message = response.json()["choices"][0]["message"]
        if message.get("refusal") or not message.get("content"):
            raise LLMError("The model returned no answer")
        return str(message["content"])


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
    else:
        if settings.openai_api_key is None:
            raise ValueError("LLM_PROVIDER=openai needs OPENAI_API_KEY to be set")
        llm = OpenAILLM(settings.openai_api_key.get_secret_value(), settings.openai_model)
    return CachedLLM(llm, cache_dir) if cache_dir else llm


def _words(text: str) -> set[str]:
    return {word for word in re.findall(r"[a-z0-9]{4,}", text.lower())}
