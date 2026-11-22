from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from fashioncs import cli
from fashioncs.data.dataset import Dataset
from fashioncs.data.load import LoadResult, SeedRefused
from fashioncs.data.validate import Issue
from fashioncs.knowledge.sources import SourceError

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


@pytest.mark.parametrize("args", [["eval", "ci"], ["eval", "local"]])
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


def test_validate_reports_zero_issues_on_shipped_data(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)  # knowledge_dir must not depend on the cwd

    result = runner.invoke(cli.app, ["validate"])

    assert result.exit_code == 0, result.output
    assert "0 issue(s)" in result.output


def test_malformed_knowledge_exits_1_without_traceback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("FASHIONCS_KNOWLEDGE_DIR", str(tmp_path))

    result = runner.invoke(cli.app, ["validate"])

    assert result.exit_code == 1
    assert "knowledge error" in result.output
    assert not isinstance(result.exception, SourceError)


@pytest.fixture
def valid_build(monkeypatch: pytest.MonkeyPatch, dataset: Dataset) -> None:
    """Skip the generate-and-validate step: these tests are about loading."""
    monkeypatch.setattr(cli, "_build_dataset", lambda _s: (dataset, []))


def _fake_seed(calls: list[bool], result: LoadResult | Exception) -> object:
    async def seed(_settings: object, _dataset: object, force: bool) -> LoadResult:
        calls.append(force)
        if isinstance(result, Exception):
            raise result
        return result

    return seed


LOADED = LoadResult(changed=True, dataset_hash="x", counts={})


def test_seed_refuses_invalid_data(
    monkeypatch: pytest.MonkeyPatch, dataset: Dataset
) -> None:
    monkeypatch.setattr(
        cli, "_build_dataset", lambda _s: (dataset, [Issue("REF", "x", "broken")])
    )
    calls: list[bool] = []
    monkeypatch.setattr(cli, "_seed", _fake_seed(calls, LOADED))

    result = runner.invoke(cli.app, ["seed"])

    assert result.exit_code == 1
    assert calls == []


@pytest.mark.usefixtures("valid_build")
def test_seed_reports_refusal_without_traceback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    refusal = SeedRefused("3 operational rows reference the seeded data")
    monkeypatch.setattr(cli, "_seed", _fake_seed([], refusal))

    result = runner.invoke(cli.app, ["seed"])

    assert result.exit_code == 1
    assert "operational rows" in result.output


@pytest.mark.usefixtures("valid_build")
def test_seed_never_runs_in_prod(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FASHIONCS_APP_MODE", "prod")
    monkeypatch.setenv("FASHIONCS_POSTGRES_PASSWORD", "marker-not-a-secret")
    calls: list[bool] = []
    monkeypatch.setattr(cli, "_seed", _fake_seed(calls, LOADED))

    result = runner.invoke(cli.app, ["seed", "--force", "--yes"])

    assert result.exit_code == 1
    assert calls == []


@pytest.mark.usefixtures("valid_build")
def test_force_asks_first_and_shows_what_it_deletes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[bool] = []
    monkeypatch.setattr(cli, "_seed", _fake_seed(calls, LOADED))

    async def busy(_settings: object) -> int:
        return 7

    monkeypatch.setattr(cli, "_operational_rows", busy)

    result = runner.invoke(cli.app, ["seed", "--force"], input="n\n")

    assert result.exit_code != 0
    assert "deletes 7 operational rows" in result.output
    assert calls == []


@pytest.mark.usefixtures("valid_build")
def test_force_with_yes_skips_the_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[bool] = []
    monkeypatch.setattr(cli, "_seed", _fake_seed(calls, LOADED))

    result = runner.invoke(cli.app, ["seed", "--force", "--yes"])

    assert result.exit_code == 0, result.output
    assert calls == [True]


@pytest.mark.usefixtures("valid_build")
def test_database_errors_get_a_hint_not_a_traceback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cli, "_seed", _fake_seed([], ConnectionRefusedError()))

    result = runner.invoke(cli.app, ["seed"])

    assert result.exit_code == 1
    assert "fashioncs migrate" in result.output


@pytest.mark.parametrize(
    ("error", "said"),
    [
        ("refused", "DemoRefused: the demo writes only to a database on this machine"),
        ("drift", "DemoDrift: no reply to 'Shop ơi'"),
        ("database", "database error (ConnectionRefusedError)"),
    ],
)
def test_the_demo_reports_a_refusal_in_one_line(
    monkeypatch: pytest.MonkeyPatch, error: str, said: str
) -> None:
    from fashioncs import demo

    raised = {
        "refused": demo.DemoRefused(
            "the demo writes only to a database on this machine"
        ),
        "drift": demo.DemoDrift("no reply to 'Shop ơi'"),
        "database": ConnectionRefusedError(),
    }[error]

    async def failing() -> demo.Transcript:
        raise raised

    monkeypatch.setattr(demo, "run_demo", failing)

    result = runner.invoke(cli.app, ["demo"])

    assert result.exit_code == 1
    assert said in result.output
    assert "Traceback" not in result.output
