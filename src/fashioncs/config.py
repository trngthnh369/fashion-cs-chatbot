"""Typed application settings, read from ``FASHIONCS_*`` environment variables.

A local ``.env`` file (gitignored) is read when present. Every field has a default
that works for keyless local development and CI, so a clean checkout runs without
any ``.env`` at all.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal, Self
from urllib.parse import urlsplit

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import URL

AppMode = Literal["dev", "test", "prod"]
LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR"]

ANTHROPIC_API_HOST = "api.anthropic.com"
# src layout, editable install: <repo>/src/fashioncs/config.py -> <repo>.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


class Settings(BaseSettings):
    """Process-wide configuration.

    Keys are never logged: secret fields are ``SecretStr`` and render as ``**********``.
    Values are read relative to the working directory (``.env``); every command
    runs from the repo root through ``uv run fashioncs``.
    """

    model_config = SettingsConfigDict(
        env_prefix="FASHIONCS_",
        env_file=".env",
        env_file_encoding="utf-8",
        # A copied .env.example has empty values; treat them as unset.
        env_ignore_empty=True,
        extra="ignore",
    )

    app_mode: AppMode = "dev"
    log_level: LogLevel = "INFO"

    postgres_host: str = "127.0.0.1"
    postgres_port: int = 55432
    postgres_user: str = "fashioncs"
    # None for the local compose stack, which uses trust auth on a loopback-only
    # port; prod refuses to start without one.
    postgres_password: SecretStr | None = None
    postgres_db: str = "fashioncs"

    # SecretStr because a real Redis URL carries its password.
    redis_url: SecretStr = SecretStr("redis://127.0.0.1:56379/0")

    anthropic_api_key: SecretStr | None = None
    # Explicit so an ambient ANTHROPIC_BASE_URL can never redirect traffic.
    anthropic_base_url: str = "https://api.anthropic.com"
    llm_fast_model: str = "claude-haiku-5-5"
    llm_strong_model: str = "claude-sonnet-5-5"
    # SDK-level retries per call; the fallback client handles cross-call cooldown.
    llm_max_retries: int = Field(default=1, ge=0, le=5)
    llm_fallback_failure_threshold: int = Field(default=3, ge=1)
    llm_fallback_cooldown_s: float = Field(default=60.0, gt=0)

    prices_path: Path | None = None

    # Synthetic world (Phase 1): authored knowledge files and the generator seed.
    # A relative value is resolved against the repo root, not the working directory.
    knowledge_dir: Path = PROJECT_ROOT / "knowledge"
    data_seed: int = 20261120

    @field_validator("knowledge_dir")
    @classmethod
    def _anchor_knowledge_dir(cls, value: Path) -> Path:
        return value if value.is_absolute() else PROJECT_ROOT / value

    @field_validator("anthropic_base_url")
    @classmethod
    def _base_url_is_safe(cls, value: str) -> str:
        """The API key is sent to this URL: https only, plain http only on loopback."""
        parts = urlsplit(value)
        if parts.scheme == "https" and parts.hostname:
            return value
        if parts.scheme == "http" and parts.hostname in _LOOPBACK_HOSTS:
            return value
        raise ValueError(
            "anthropic_base_url must be https (plain http only on loopback)"
        )

    @model_validator(mode="after")
    def _prod_is_hardened(self) -> Self:
        if self.app_mode != "prod":
            return self
        if self.postgres_password is None:
            raise ValueError("prod requires FASHIONCS_POSTGRES_PASSWORD to be set")
        if urlsplit(self.anthropic_base_url).hostname != ANTHROPIC_API_HOST:
            raise ValueError(
                f"prod requires anthropic_base_url on {ANTHROPIC_API_HOST}"
            )
        return self

    def database_url(self) -> URL:
        """Build the async SQLAlchemy URL; the password stays out of ``repr``."""
        return URL.create(
            drivername="postgresql+asyncpg",
            username=self.postgres_user,
            password=(
                self.postgres_password.get_secret_value()
                if self.postgres_password is not None
                else None
            ),
            host=self.postgres_host,
            port=self.postgres_port,
            database=self.postgres_db,
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached process settings."""
    return Settings()
