from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import SecretStr, ValidationError

from fashioncs.config import Settings


def test_settings_defaults_load_without_env_file(settings: Settings) -> None:
    assert settings.app_mode == "dev"
    assert settings.anthropic_api_key is None
    assert settings.llm_fast_model == "claude-haiku-5-5"
    assert settings.anthropic_base_url == "https://api.anthropic.com"


def test_settings_read_prefixed_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FASHIONCS_APP_MODE", "test")
    monkeypatch.setenv("FASHIONCS_POSTGRES_PORT", "6000")
    monkeypatch.setenv("FASHIONCS_ANTHROPIC_API_KEY", "dummy-key-for-test")

    loaded = Settings(_env_file=None)

    assert loaded.app_mode == "test"
    assert loaded.postgres_port == 6000
    assert loaded.anthropic_api_key is not None
    assert loaded.anthropic_api_key.get_secret_value() == "dummy-key-for-test"


def test_settings_ignore_unprefixed_anthropic_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "ambient-key")

    assert Settings(_env_file=None).anthropic_api_key is None


def test_settings_treat_empty_values_as_unset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("FASHIONCS_APP_MODE=\nFASHIONCS_ANTHROPIC_API_KEY=\n")

    loaded = Settings(_env_file=env_file)

    assert loaded.app_mode == "dev"
    assert loaded.anthropic_api_key is None


def test_settings_reject_invalid_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FASHIONCS_APP_MODE", "staging")

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_secrets_never_appear_in_repr() -> None:
    loaded = Settings(
        _env_file=None,
        anthropic_api_key=SecretStr("very-secret-value"),
        postgres_password=SecretStr("db-secret-value"),
    )

    rendered = repr(loaded) + str(loaded.model_dump())
    assert "very-secret-value" not in rendered
    assert "db-secret-value" not in rendered
    assert "db-secret-value" not in repr(loaded.database_url())


def test_redis_url_is_secret() -> None:
    loaded = Settings(
        _env_file=None, redis_url=SecretStr("redis://marker-host-7f3a:6379/0")
    )

    assert "marker-host-7f3a" not in repr(loaded)
    assert loaded.redis_url.get_secret_value().startswith("redis://")


def test_prod_requires_a_postgres_password() -> None:
    with pytest.raises(ValidationError, match="POSTGRES_PASSWORD"):
        Settings(_env_file=None, app_mode="prod")


def test_prod_accepts_overridden_password() -> None:
    loaded = Settings(
        _env_file=None,
        app_mode="prod",
        postgres_password=SecretStr("a-real-one"),
        trace_hash_key=SecretStr("k" * 32),
    )

    assert loaded.app_mode == "prod"


def test_prod_with_a_page_requires_our_app_id() -> None:
    hardened = {
        "app_mode": "prod",
        "postgres_password": SecretStr("a-real-one"),
        "trace_hash_key": SecretStr("k" * 32),
        "messenger_page_tokens": {"page-1": SecretStr("t")},
    }
    with pytest.raises(ValidationError, match="MESSENGER_APP_ID"):
        Settings(_env_file=None, **hardened)  # type: ignore[arg-type]

    loaded = Settings(_env_file=None, messenger_app_id="1234", **hardened)  # type: ignore[arg-type]
    assert loaded.messenger_app_id == "1234"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("messenger_app_id", chr(0x661) + chr(0x662)),  # Arabic-Indic digits
        ("messenger_app_id", chr(0xFF11)),  # a full-width one
        ("graph_api_version", "v" + chr(0x662) + "7.0"),
    ],
)
def test_platform_ids_take_ascii_digits_only(field: str, value: str) -> None:
    with pytest.raises(ValidationError, match=field):
        Settings(_env_file=None, **{field: value})  # type: ignore[arg-type]


def test_prod_rejects_non_anthropic_base_url() -> None:
    with pytest.raises(ValidationError, match="anthropic_base_url"):
        Settings(
            _env_file=None,
            app_mode="prod",
            postgres_password=SecretStr("a-real-one"),
            anthropic_base_url="https://proxy.example.test",
        )


@pytest.mark.parametrize(
    "url", ["http://api.example.test", "ftp://api.anthropic.com", "not a url"]
)
def test_base_url_must_be_https_or_loopback(url: str) -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, anthropic_base_url=url)


def test_base_url_allows_plain_http_on_loopback() -> None:
    loaded = Settings(_env_file=None, anthropic_base_url="http://127.0.0.1:8080")

    assert loaded.anthropic_base_url == "http://127.0.0.1:8080"


def test_workspace_id_is_optional_and_read_from_env_file(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("FASHIONCS_ANTHROPIC_WORKSPACE_ID=wrkspc_Test-01\n")

    assert Settings(_env_file=None).anthropic_workspace_id is None
    assert Settings(_env_file=env_file).anthropic_workspace_id == "wrkspc_Test-01"


def test_empty_workspace_id_is_unset(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("FASHIONCS_ANTHROPIC_WORKSPACE_ID=\n")

    assert Settings(_env_file=env_file).anthropic_workspace_id is None


@pytest.mark.parametrize(
    "value", ["wrkspc 01", "wrkspc\r\nx-evil: 1", "wrkspc:01", "é", "w" * 129]
)
def test_workspace_id_must_be_header_safe(value: str) -> None:
    with pytest.raises(ValidationError, match="anthropic_workspace_id"):
        Settings(_env_file=None, anthropic_workspace_id=value)


def test_staff_are_alerted_before_a_requester_is_refused() -> None:
    with pytest.raises(ValidationError, match="order_lookup_alert_failures"):
        Settings(
            _env_file=None,
            order_lookup_alert_failures=6,
            order_lookup_max_failures=5,
        )


def test_staff_are_alerted_before_an_order_budget_is_spent() -> None:
    with pytest.raises(ValidationError, match="order_lookup_order_failure_budget"):
        Settings(
            _env_file=None,
            order_lookup_order_alert_failures=6,
            order_lookup_order_failure_budget=5,
        )


def test_one_requester_cannot_spend_the_whole_page_budget() -> None:
    with pytest.raises(ValidationError, match="order_lookup_page_failure_budget"):
        Settings(
            _env_file=None,
            order_lookup_page_failure_budget=4,
            order_lookup_max_failures=5,
        )
