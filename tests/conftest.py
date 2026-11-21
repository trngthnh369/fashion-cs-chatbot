"""Shared fixtures. Tests never read a developer's .env or ambient API credentials."""

from __future__ import annotations

import os
from collections.abc import Iterator

import pytest
import structlog

from fashioncs.config import Settings, get_settings
from fashioncs.knowledge.restore import default_teencode

_ISOLATED_PREFIXES = ("ANTHROPIC_", "FASHIONCS_")


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    for name in list(os.environ):
        if name.startswith(_ISOLATED_PREFIXES):
            monkeypatch.delenv(name)
    # Covers get_settings() too, not only the `settings` fixture.
    monkeypatch.setitem(Settings.model_config, "env_file", None)
    get_settings.cache_clear()
    default_teencode.cache_clear()
    yield
    get_settings.cache_clear()
    default_teencode.cache_clear()
    structlog.reset_defaults()
    structlog.contextvars.clear_contextvars()


@pytest.fixture
def settings() -> Settings:
    """Default settings with no .env file and no API key."""
    return Settings(_env_file=None)
