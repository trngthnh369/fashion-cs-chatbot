"""A publish over a failed gate: dev or test databases only, with a recorded reason."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, cast

import pytest
from pydantic import SecretStr
from typer.testing import CliRunner

from fashioncs import cli
from fashioncs.config import Settings
from fashioncs.retrieval.ops import (
    GateFailed,
    check_skip_gate,
    run_index,
    skipped_gate_report,
)

runner = CliRunner()


@pytest.mark.parametrize("mode", ["dev", "test"])
def test_a_dev_or_test_skip_keeps_its_reason(mode: str) -> None:
    assert check_skip_gate(mode, "  dev-only publish  ") == "dev-only publish"


@pytest.mark.parametrize("mode", ["prod", "simulator"])
def test_a_skip_outside_dev_and_test_is_refused(mode: str) -> None:
    with pytest.raises(GateFailed, match="needs the gate"):
        check_skip_gate(mode, "anything")


@pytest.mark.parametrize("reason", [None, "", "   "])
def test_a_skip_without_a_reason_is_refused(reason: str | None) -> None:
    with pytest.raises(GateFailed, match="--reason"):
        check_skip_gate("dev", reason)


def test_a_skip_with_no_declared_mode_is_refused() -> None:
    with pytest.raises(GateFailed, match="FASHIONCS_APP_MODE"):
        check_skip_gate(None, "anything")


@pytest.mark.parametrize("mode", ["prod", None])
def test_run_index_refuses_a_skip_before_any_build_work(mode: str | None) -> None:
    # No engine and no context: the refusal must come before either is touched.
    with pytest.raises(GateFailed):
        asyncio.run(
            run_index(
                cast(Any, None),
                cast(Any, None),
                Path("."),
                "cache",
                skip_gate=True,
                skip_reason="x",
                app_mode=mode,
            )
        )


def test_the_build_log_keeps_the_reason_and_what_the_gate_said() -> None:
    report = skipped_gate_report(
        "dev-only publish over typo.kb_mrr 0.742 vs 0.75",
        "dev",
        {"variants": {"typo": {"kb_mrr": {"mean": 0.742456}}}},
        ["typo.kb_mrr"],
        ["no_accent.kb_mrr"],
    )

    assert report["gate"] == "skipped"
    assert report["app_mode"] == "dev"
    assert report["failures"] == ["typo.kb_mrr"]
    assert report["floor"] == ["no_accent.kb_mrr"]
    assert report["metrics"]["variants"]["typo"]["kb_mrr"]["mean"] == 0.7425


def _prod() -> Settings:
    return Settings(
        _env_file=None,
        app_mode="prod",
        postgres_password=SecretStr("not-a-real-password"),
        trace_hash_key=SecretStr("k" * 32),
    )


def test_cli_refuses_a_prod_skip_before_any_build_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cli, "get_settings", _prod)

    def no_engine(*args: object) -> None:
        raise AssertionError("no database work may start")

    monkeypatch.setattr(cli, "_with_engine", no_engine)

    result = runner.invoke(cli.app, ["index", "--skip-gate", "--reason", "x"])

    assert result.exit_code == 2
    assert "needs the gate" in result.output


def _dev(*, declared: bool) -> Settings:
    if declared:
        return Settings(_env_file=None, app_mode="dev")
    return Settings(_env_file=None)


@pytest.mark.parametrize("declared", [True, False])
def test_cli_refuses_a_skip_without_a_reason_or_a_declared_mode(
    monkeypatch: pytest.MonkeyPatch, declared: bool
) -> None:
    monkeypatch.delenv("FASHIONCS_APP_MODE", raising=False)
    monkeypatch.setattr(cli, "get_settings", lambda: _dev(declared=declared))
    monkeypatch.setattr(
        cli, "_with_engine", lambda *a: (_ for _ in ()).throw(AssertionError)
    )

    result = runner.invoke(cli.app, ["index", "--skip-gate"])

    assert result.exit_code == 2
    assert ("--reason" if declared else "FASHIONCS_APP_MODE") in result.output
