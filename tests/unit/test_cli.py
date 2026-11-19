from __future__ import annotations

import pytest
from typer.testing import CliRunner

from fashioncs import cli

runner = CliRunner()


class FakeRun:
    def __init__(self, returncode: int = 0) -> None:
        self.returncode = returncode
        self.argvs: list[list[str]] = []

    def __call__(self, argv: list[str], **_kwargs: object) -> FakeRun:
        self.argvs.append(argv)
        return self


@pytest.fixture
def fake_run(monkeypatch: pytest.MonkeyPatch) -> FakeRun:
    run = FakeRun()
    monkeypatch.setattr(cli.subprocess, "run", run)
    monkeypatch.setattr(cli.shutil, "which", lambda name: name)
    return run


@pytest.mark.parametrize(
    "args", [["seed"], ["index"], ["embed-cache", "refresh"], ["eval", "ci"]]
)
def test_unbuilt_commands_exit_2_and_name_the_phase(args: list[str]) -> None:
    result = runner.invoke(cli.app, args)

    assert result.exit_code == 2
    assert "Phase" in result.output


def test_up_waits_for_healthy_stack(fake_run: FakeRun) -> None:
    result = runner.invoke(cli.app, ["up"])

    assert result.exit_code == 0
    assert fake_run.argvs == [["docker", "compose", "up", "-d", "--wait"]]


def test_down_with_volumes_asks_first(fake_run: FakeRun) -> None:
    result = runner.invoke(cli.app, ["down", "-v"], input="n\n")

    assert result.exit_code != 0
    assert fake_run.argvs == []


def test_down_with_volumes_and_yes_skips_the_prompt(fake_run: FakeRun) -> None:
    result = runner.invoke(cli.app, ["down", "-v", "--yes"])

    assert result.exit_code == 0
    assert fake_run.argvs == [["docker", "compose", "down", "-v"]]


def test_failing_tool_propagates_its_exit_code(
    monkeypatch: pytest.MonkeyPatch, fake_run: FakeRun
) -> None:
    fake_run.returncode = 3

    result = runner.invoke(cli.app, ["typecheck"])

    assert result.exit_code == 3


def test_missing_docker_gives_a_clear_message(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli.shutil, "which", lambda _name: None)

    result = runner.invoke(cli.app, ["up"])

    assert result.exit_code == 127
    assert "docker is not on PATH" in result.output
