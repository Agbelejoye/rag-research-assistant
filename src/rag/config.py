"""Application settings, read from environment variables or a local .env file."""

from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings. API keys are secrets and are masked when printed."""

    model_config = SettingsConfigDict(env_file=".env", env_ignore_empty=True, extra="ignore")

    anthropic_api_key: SecretStr | None = None
    openai_api_key: SecretStr | None = None
    llm_provider: Literal["mock", "anthropic", "openai"] = "mock"
    embedding_backend: Literal["sentence-transformers", "openai"] = "sentence-transformers"
