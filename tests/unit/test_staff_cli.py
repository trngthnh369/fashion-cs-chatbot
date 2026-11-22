"""Staff and kill-switch commands refuse bad staff, conversation, alert and page ids
up front."""

from __future__ import annotations

import pytest
from typer.testing import CliRunner

from fashioncs import cli

runner = CliRunner()


def _no_database(*args: object) -> None:
    raise AssertionError("no database work may start")


@pytest.mark.parametrize(
    "argv",
    [
        ["staff", "take", "fb:p:u", "--by", "  "],
        ["staff", "release", "fb:p:u", "--by", ""],
        ["staff", "ack", "7", "--by", " "],
        ["staff", "take", "fb:p:u", "--by", "x" * 65],
        ["staff", "take", "fb:p:u", "--by", "ann\nfake log line"],
        ["staff", "take", "fb:p:u", "--by", "\x1b[31mann"],
        ["staff", "take", "cv-1; drop", "--by", "ann"],
        ["staff", "release", "x" * 65, "--by", "ann"],
        ["staff", "ack", "0", "--by", "ann"],
        ["staff", "ack", str(2**63), "--by", "ann"],
        ["staff", "replied", "fb:p:u", "--by", "ann\nfake"],
        ["staff", "replied", "cv-1; drop", "--by", "ann"],
        ["bot", "off", "--by", " "],
        ["bot", "off", "--by", "ann", "--page", "p 1"],
        ["bot", "on", "--by", "ann", "--page", "x" * 65],
    ],
)
def test_a_staff_command_refuses_bad_ids_before_any_database_work(
    monkeypatch: pytest.MonkeyPatch, argv: list[str]
) -> None:
    monkeypatch.setattr(cli, "_with_engine", _no_database)

    result = runner.invoke(cli.app, argv)

    assert result.exit_code == 2


def test_staff_commands_are_listed() -> None:
    result = runner.invoke(cli.app, ["staff", "--help"])

    assert result.exit_code == 0
    for command in ("take", "release", "alerts", "ack", "replied", "sweep"):
        assert command in result.output


def test_bot_switch_commands_are_listed() -> None:
    result = runner.invoke(cli.app, ["bot", "--help"])

    assert result.exit_code == 0
    for command in ("off", "on", "status"):
        assert command in result.output
