"""Application settings, read from environment variables or a local .env file."""

from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings. API keys are secrets and are masked when printed."""

    model_config = SettingsConfigDict(env_file=".env", env_ignore_empty=True, extra="ignore")

    anthropic_api_key: SecretStr | None = None
    openai_api_key: SecretStr | None = None
    openrouter_api_key: SecretStr | None = None
    llm_provider: Literal["mock", "anthropic", "openai", "openrouter"] = "mock"
    embedding_backend: Literal["sentence-transformers", "openai"] = "sentence-transformers"
    anthropic_model: str = "claude-opus-5-5"
    # Another server with Anthropic's API, such as a model router. Empty means Anthropic itself.
    anthropic_endpoint: str | None = None
    openai_model: str = "gpt-5-mini"
    # Only free OpenRouter models are allowed: "openrouter/free" or an ID ending in ":free".
    openrouter_model: str = "openrouter/free"
    # Questions whose best passage is less similar than this are answered "not in corpus".
    min_relevance: float = 0.45
