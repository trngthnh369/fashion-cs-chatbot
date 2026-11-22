"""Retention settings, the cutoff guards and the CLI's dry-run default."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from fashioncs import cli
from fashioncs.config import Settings
from fashioncs.db import retention
from fashioncs.db.retention import LedgerPurged, Purged, TranscriptsPurged

runner = CliRunner()


def test_the_open_ticket_maximum_never_shortens_the_retention() -> None:
    with pytest.raises(ValidationError, match="retention_transcript_max_days"):
        Settings(
            _env_file=None,
            retention_transcript_days=30,
            retention_transcript_max_days=20,
        )


def test_the_draft_retention_is_at_least_a_week() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, retention_draft_days=6)


def test_the_transcript_retention_is_at_least_a_week() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, retention_transcript_days=6)


def test_the_ledger_retention_must_outlive_the_longest_budget_window() -> None:
    with pytest.raises(ValidationError, match="outlive the longest budget window"):
        Settings(_env_file=None, retention_ledger_days=1)  # the 24 h conversation cap
    assert Settings(_env_file=None, retention_ledger_days=2).retention_ledger_days == 2


@pytest.mark.parametrize(
    "windows",
    [
        # Each window alone, exactly as long as the retention: equal is refused.
        {"budget_conversation_window_hours": 24},
        {"budget_conversation_window_hours": 1, "budget_global_window_minutes": 1440},
        {
            "budget_conversation_window_hours": 1,
            "budget_page_window_minutes": 1440,
            "budget_global_window_minutes": 1440,
        },
    ],
)
def test_every_budget_window_counts_against_the_ledger_retention(
    windows: dict[str, int],
) -> None:
    with pytest.raises(ValidationError, match="outlive the longest budget window"):
        Settings(_env_file=None, retention_ledger_days=1, **windows)  # type: ignore[arg-type]


def test_a_retention_longer_than_every_window_is_accepted() -> None:
    settings = Settings(
        _env_file=None,
        retention_ledger_days=1,
        budget_conversation_window_hours=1,
        budget_page_window_minutes=60,
        budget_global_window_minutes=60,
    )

    assert settings.retention_ledger_days == 1


def test_the_retention_defaults() -> None:
    settings = Settings(_env_file=None)

    assert (settings.retention_transcript_days, settings.retention_ledger_days) == (
        30,
        7,
    )


@pytest.mark.parametrize(
    ("now", "keep"),
    [
        (datetime(2026, 11, 22), timedelta(days=30)),  # a naive clock
        (datetime(2026, 11, 22, tzinfo=UTC), timedelta(0)),  # nothing kept
    ],
)
def test_a_bad_clock_or_window_is_refused_before_any_work(
    now: datetime, keep: timedelta
) -> None:
    windows = retention.TranscriptWindows(keep, keep, keep)
    job = retention.purge_transcripts(None, now, windows, apply=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=r"timezone aware|must be positive"):
        asyncio.run(job)


def _fake_call(
    seen: list[bool], result: Any
) -> Callable[[Callable[[Any], Awaitable[Any]]], Any]:
    def call(work: Callable[[Any], Awaitable[Any]]) -> Any:
        return asyncio.run(work(None))

    async def job(
        _sessions: Any, _now: datetime, _keep: timedelta, apply: bool, by: Any
    ) -> Any:
        seen.append(apply)
        assert (by is not None) == apply  # an applied run names who ran it
        return result(apply)

    call.job = job  # type: ignore[attr-defined]
    return call


def test_the_transcript_job_is_a_dry_run_unless_applied(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[bool] = []
    call = _fake_call(
        seen,
        lambda apply: TranscriptsPurged(
            Purged(3, apply),
            Purged(2, apply),
            Purged(4, apply),
            Purged(7, apply),
            1,
            5,
            6,
        ),
    )
    monkeypatch.setattr(cli, "_staff_call", call)
    monkeypatch.setattr(retention, "purge_transcripts", call.job)  # type: ignore[attr-defined]

    dry = runner.invoke(cli.app, ["retention", "transcripts"])
    applied = runner.invoke(
        cli.app, ["retention", "transcripts", "--apply", "--by", "staff-01"]
    )

    assert seen == [False, True]
    out = dry.output.replace("\n", " ")
    assert "turns not yet scrubbed: 3" in out
    assert "personal data: 2" in out
    assert "contact: 4" in out
    assert "queued messages with text: 7" in out
    assert "scrubbed anyway: 6" in out
    assert "open ticket: 5" in out
    assert "saved write: 1 (dry run" in out
    assert "(done)" in applied.output


@pytest.mark.parametrize("job", ["transcripts", "ledger"])
def test_an_applied_run_without_a_staff_id_is_refused(
    monkeypatch: pytest.MonkeyPatch, job: str
) -> None:
    def no_database(_work: Any) -> Any:
        raise AssertionError("no database work before the check")

    monkeypatch.setattr(cli, "_staff_call", no_database)

    out = runner.invoke(cli.app, ["retention", job, "--apply"])

    assert out.exit_code == 2
    assert "--apply needs --by" in out.output


def test_the_ledger_job_reports_counts_only(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[bool] = []
    result = lambda apply: LedgerPurged(Purged(4, apply), Purged(9, apply))  # noqa: E731
    call = _fake_call(seen, result)
    monkeypatch.setattr(cli, "_staff_call", call)
    monkeypatch.setattr(retention, "purge_ledger", call.job)  # type: ignore[attr-defined]

    out = runner.invoke(cli.app, ["retention", "ledger"])  # a dry run: no --by

    assert seen == [False]
    assert "4 budget windows, 9 consumed turns (dry run" in out.output
