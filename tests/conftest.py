"""Shared fixtures. Tests never read a developer's .env or ambient API credentials."""

from __future__ import annotations

import logging
import os
import sys
from collections.abc import Iterator, MutableMapping
from typing import Any

import pytest
import structlog

from fashioncs.config import Settings, get_settings
from fashioncs.knowledge.restore import default_teencode
from fashioncs.obs import logging as obs
from fashioncs.obs.logging import unsafe_keys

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
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    hook = sys.excepthook
    yield
    # configure_logging replaces these: the next test starts from the defaults.
    root.handlers, root.level = handlers, level
    sys.excepthook = hook
    logging.captureWarnings(False)
    get_settings.cache_clear()
    default_teencode.cache_clear()
    structlog.reset_defaults()
    structlog.contextvars.clear_contextvars()


@pytest.fixture(autouse=True)
def _raw_logs_are_clean(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Every event the code logs, before redaction, already fits the allowlist.

    The allowlist processor is a backstop: across the whole suite it must never
    have anything to redact or mask, so no customer text, name, phone or address
    reaches a log even if the processor were misconfigured. The check runs in
    the default chain and in every chain ``configure_logging`` builds (the CLI
    tests), right before redaction, so the turn context and the level are
    checked too. ``test_logging`` overrides this fixture: it logs unsafe values
    on purpose.
    """
    unsafe: list[tuple[Any, list[str]]] = []

    def check(
        _logger: Any, _method: str, event_dict: MutableMapping[str, Any]
    ) -> MutableMapping[str, Any]:
        bad = unsafe_keys(event_dict)
        if bad:
            unsafe.append((event_dict.get("event"), bad))
        return event_dict

    default = structlog.get_config()["processors"]
    structlog.configure(processors=[*default[:-1], check, default[-1]])
    at = obs.PROCESSORS.index(obs.allowlist)
    patched = (*obs.PROCESSORS[:at], check, *obs.PROCESSORS[at:])
    monkeypatch.setattr(obs, "PROCESSORS", patched)
    yield
    assert unsafe == [], f"log events the allowlist would redact: {unsafe}"


@pytest.fixture
def settings() -> Settings:
    """Default settings with no .env file and no API key."""
    return Settings(_env_file=None)


def pytest_addoption(parser: pytest.Parser) -> None:
    # ``fashioncs eval report``: each Tier 1 scenario run appends its record
    # (ids and failure ids only, ``eval.report.ScenarioRecord``) to this file.
    parser.addoption("--eval-records", default=None, help="JSON lines path")
