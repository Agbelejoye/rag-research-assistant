"""Tests for application settings."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from rag.config import Settings

ENV_VARS = (
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
    "OPENROUTER_API_KEY",
    "LLM_PROVIDER",
    "EMBEDDING_BACKEND",
)


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Keep the developer's real environment and .env file out of the tests."""
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)


def test_defaults_are_free_and_local() -> None:
    settings = Settings()
    assert settings.llm_provider == "mock"
    assert settings.embedding_backend == "sentence-transformers"
    assert settings.anthropic_api_key is None
    assert settings.openai_api_key is None


def test_reads_dotenv_and_treats_blank_values_as_unset(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("OPENAI_API_KEY=\nLLM_PROVIDER=anthropic\n")
    settings = Settings()
    assert settings.llm_provider == "anthropic"
    assert settings.openai_api_key is None


def test_api_key_is_masked_when_printed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-test-value")
    settings = Settings()
    assert settings.anthropic_api_key is not None
    assert settings.anthropic_api_key.get_secret_value() == "fake-test-value"
    assert "fake-test-value" not in repr(settings)


def test_unknown_provider_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "unknown")
    with pytest.raises(ValidationError):
        Settings()
