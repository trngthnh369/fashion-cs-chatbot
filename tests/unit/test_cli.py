from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from pydantic import SecretStr
from typer.testing import CliRunner

from fashioncs import cli
from fashioncs.config import Settings
from fashioncs.data.dataset import Dataset
from fashioncs.data.load import LoadResult, SeedRefused
from fashioncs.data.validate import Issue
from fashioncs.eval.scenarios import load_scenarios
from fashioncs.knowledge.sources import KnowledgeBase, SourceError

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


def _no_tier2(*_args: object) -> None:
    raise AssertionError("Tier 2 must not start")


def test_eval_local_refuses_without_a_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "_tier2", _no_tier2)

    result = runner.invoke(cli.app, ["eval", "local", "--yes"])

    assert result.exit_code == 2
    assert "no model key" in result.output


def test_eval_local_estimates_and_waits_for_yes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    keyed = Settings(_env_file=None, anthropic_api_key=SecretStr("sk-test-not-real"))
    monkeypatch.setattr(cli, "get_settings", lambda: keyed)
    monkeypatch.setattr(cli, "_tier2", _no_tier2)

    result = runner.invoke(cli.app, ["eval", "local", "--runs", "2"])

    assert result.exit_code == 2
    assert "coverage set:" in result.output
    assert "estimate:" in result.output
    assert "for the simulated customer" in result.output
    assert "it stops past USD" in result.output
    assert "add --yes" in result.output


def test_eval_local_refuses_a_latency_file_of_another_protocol(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    keyed = Settings(_env_file=None, anthropic_api_key=SecretStr("sk-test-not-real"))
    monkeypatch.setattr(cli, "get_settings", lambda: keyed)
    monkeypatch.setattr(cli, "_tier2", _no_tier2)
    stale = tmp_path / "latency.json"
    stale.write_text(
        '{"protocol_digest": "0", "burst": "single", "concurrency": 1, '
        '"blended_p95_s": 1.0}',
        encoding="utf-8",
    )

    result = runner.invoke(cli.app, ["eval", "local", "--yes", "--latency", str(stale)])

    assert result.exit_code == 2
    assert "not of the committed protocol" in result.output


def test_eval_local_carries_a_non_gated_latency_run_as_reported_only(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from fashioncs.eval.latency import digest

    keyed = Settings(_env_file=None, anthropic_api_key=SecretStr("sk-test-not-real"))
    monkeypatch.setattr(cli, "get_settings", lambda: keyed)
    seen: list[object] = []

    def stop(*args: object) -> None:
        seen.extend(args)
        raise RuntimeError("stop before any spend")

    monkeypatch.setattr(cli, "_tier2", stop)
    run = tmp_path / "latency.json"
    run.write_text(
        json.dumps(
            {
                "protocol_digest": digest(cli.LATENCY_PROTOCOL),
                "burst": "two_quick",
                "concurrency": 1,
                "blended_p95_s": 5.0,
                "weights_rule": "each journey's share of the coverage-set variants",
            }
        ),
        encoding="utf-8",
    )

    runner.invoke(cli.app, ["eval", "local", "--yes", "--latency", str(run)])

    p95, note = seen[4], seen[5]
    assert p95 is None  # reported, never gated
    assert isinstance(note, str)
    assert "reported, never gated: burst two_quick" in note
    assert "share of the coverage-set variants" in note


def test_a_tier2_report_with_nothing_graded_exits_1(
    tmp_path: Path, knowledge: KnowledgeBase
) -> None:
    from fashioncs.eval.applicability_eval import measure
    from fashioncs.eval.report import Report, ScenarioRecord

    aborted = ScenarioRecord(
        id="v",
        family="f",
        journey="policy",
        style="plain",
        must_fail=(),
        failures=(),
        turns=(),
        aborted="simulator:refused",
    )
    report = Report(
        made=date(2026, 11, 25),
        revision="t",
        plan_revision="t",
        records=(aborted,),
        applicability=measure(knowledge),
        gaps=(),
        value_kinds=(),
        tier="2",
    )

    with pytest.raises(cli.typer.Exit) as exc:
        cli._write_report(report, tmp_path)

    assert exc.value.exit_code == 1
    assert (tmp_path / "tier2-2026-11-25.json").is_file()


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


def _gate_report(typo_mrr: float) -> dict[str, Any]:
    accented = {
        "kb_recall5": {"mean": 0.92},
        "kb_mrr": {"mean": 0.765},
        "product_recall5": {"mean": 0.956},
    }
    typo = {"kb_mrr": {"mean": typo_mrr}}
    return {"metrics": {"variants": {"accented": accented, "typo": typo}}, "floor": []}


def _fake_gate(
    monkeypatch: pytest.MonkeyPatch, typo_mrr: float, failures: list[str]
) -> list[tuple[str, str, bool]]:
    calls: list[tuple[str, str, bool]] = []

    def gate(
        split: str, encoder: str, write_baseline: bool
    ) -> tuple[dict[str, Any], list[str]]:
        calls.append((split, encoder, write_baseline))
        return _gate_report(typo_mrr), failures

    monkeypatch.setattr(cli, "_retrieval_report", gate)
    return calls


def test_eval_ci_runs_the_suite_strictly_then_the_gate_and_names_the_open_gap(
    fake_run: FakeRun, monkeypatch: pytest.MonkeyPatch
) -> None:
    envs: list[dict[str, str] | None] = []

    def run(argv: list[str], **kwargs: object) -> FakeRun:
        envs.append(kwargs.get("env"))  # type: ignore[arg-type]
        return fake_run(argv)

    monkeypatch.setattr(cli.subprocess, "run", run)
    calls = _fake_gate(monkeypatch, 0.7449, ["typo.kb_mrr"])

    result = runner.invoke(cli.app, ["eval", "ci"])

    assert result.exit_code == 0, result.output
    assert fake_run.argvs[0][-3:] == ["pytest", "-p", "no:cacheprovider"]
    assert envs[0] is not None
    assert envs[0]["CI"] == "1"
    assert calls == [("dev", "cache", False)]
    assert "open known gap: typo.kb_mrr 0.7449 below 0.75" in result.output
    assert result.output.count(cli.TIER1_LABEL) == 2  # at the start and the end
    assert "open known gaps: typo.kb_mrr" in result.output
    assert "gate passed" not in result.output


def test_eval_ci_fails_when_a_known_gap_drops_below_its_recorded_value(
    fake_run: FakeRun, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_gate(monkeypatch, 0.7441, ["typo.kb_mrr"])

    result = runner.invoke(cli.app, ["eval", "ci"])

    assert result.exit_code == 1
    assert "typo.kb_mrr: 0.7441 below its recorded 0.7449" in result.output


def test_eval_ci_fails_on_any_cell_that_is_not_a_known_gap(
    fake_run: FakeRun, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_gate(monkeypatch, 0.7449, ["typo.kb_mrr", "accented.kb_recall5"])

    result = runner.invoke(cli.app, ["eval", "ci"])

    assert result.exit_code == 1
    assert "eval ci failed:\n  accented.kb_recall5" in result.output


def test_eval_ci_stops_when_the_suite_fails(
    fake_run: FakeRun, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_run.returncode = 1
    calls = _fake_gate(monkeypatch, 0.7449, ["typo.kb_mrr"])

    result = runner.invoke(cli.app, ["eval", "ci"])

    assert result.exit_code == 1
    assert calls == []


def test_eval_retrieval_stays_strict_on_a_known_gap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_gate(monkeypatch, 0.7449, ["typo.kb_mrr"])

    result = runner.invoke(cli.app, ["eval", "retrieval"])

    assert result.exit_code == 1
    assert "gate failed:\n  typo.kb_mrr" in result.output


# --- eval gate and digest (Phase 7.4) ------------------------------------------------


def _report_file(
    tmp_path: Path,
    name: str,
    leak: bool = False,
    tier: str = "1",
    **changes: Any,
) -> Path:
    """A report pair's JSON whose metrics follow from its one record."""
    import json

    from fashioncs.eval.report import ScenarioRecord, record_metrics

    failures = [["leak:amount", 1, "Phrase (segment 1)"]] if leak else []
    record = {
        "id": "policy-x",
        "family": "policy-x",
        "journey": "policy",
        "style": "plain",
        "must_fail": [],
        "failures": failures,
        "turns": [[1, "policy_faq"]],
        "checked": [],
    }
    metrics = {
        "tier": tier,
        **record_metrics([ScenarioRecord.from_json(record)]),
        "applicability_accepted": 0,
        "latency_p95_s": None,
        "cost_avg_usd": None,
    } | changes
    path = tmp_path / name
    path.write_text(json.dumps({"metrics": metrics, "records": [record]}), "utf-8")
    return path


def test_the_gate_does_not_run_without_a_baseline(tmp_path: Path) -> None:
    run = _report_file(tmp_path, "run.json")

    result = runner.invoke(
        cli.app, ["eval", "gate", "--run", str(run), "--baseline", str(tmp_path / "no")]
    )

    assert result.exit_code == 2
    assert "owner checklist" in result.output


def test_the_gate_exits_1_on_a_leak_and_names_what_it_did_not_measure(
    tmp_path: Path,
) -> None:
    base = _report_file(tmp_path, "base.json")
    leaky = _report_file(tmp_path, "run.json", leak=True)

    args = ["eval", "gate", "--run", str(leaky), "--baseline", str(base)]
    failed = runner.invoke(cli.app, args)
    passed = runner.invoke(cli.app, [*args[:3], str(base), *args[4:]])

    assert failed.exit_code == 1
    assert "leaks: 1" in failed.output
    assert passed.exit_code == 0
    assert "not measured: latency_p95_s" in passed.output


def test_the_gate_refuses_to_compare_tiers(tmp_path: Path) -> None:
    base = _report_file(tmp_path, "base.json", tier="2")
    run = _report_file(tmp_path, "run.json")

    result = runner.invoke(
        cli.app, ["eval", "gate", "--run", str(run), "--baseline", str(base)]
    )

    assert result.exit_code == 2


def test_the_digest_groups_a_reports_failures(tmp_path: Path) -> None:
    report = _report_file(tmp_path, "run.json", leak=True)

    result = runner.invoke(cli.app, ["eval", "digest", "--report", str(report)])

    assert result.exit_code == 0
    assert "- leak:amount x1 (policy-x)" in result.output


def test_the_gate_refuses_metrics_that_disagree_with_their_records(
    tmp_path: Path,
) -> None:
    base = _report_file(tmp_path, "base.json")
    forged = _report_file(tmp_path, "run.json", leak=True, leaks=0)

    result = runner.invoke(
        cli.app, ["eval", "gate", "--run", str(forged), "--baseline", str(base)]
    )

    assert result.exit_code == 2
    assert "disagree with its records: ['leaks']" in result.output


def test_the_report_is_written_with_its_failing_scenarios(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import json

    def failing_run(argv: list[str], **_kwargs: object) -> FakeRun:
        path = Path(next(a for a in argv if a.startswith("--eval-records="))[15:])
        lines = []
        for s in load_scenarios(cli.PROJECT_ROOT / "eval" / "scenarios"):
            failures = [list(f) for f in [(m, 1, "") for m in s.must_fail]]
            if s.id == "policy-return-window":
                failures = [["expect:window", 1, ""]]
            lines.append(
                json.dumps(
                    {
                        "id": s.id,
                        "family": s.family_id,
                        "journey": s.journey,
                        "style": "plain",
                        "must_fail": list(s.must_fail),
                        "failures": failures,
                        "turns": [[1, "policy_faq"]],
                        "checked": [],
                    }
                )
            )
        path.write_text("\n".join(lines), "utf-8")
        return FakeRun(returncode=1)  # pytest: a scenario failed

    monkeypatch.setattr(cli.subprocess, "run", failing_run)
    monkeypatch.setattr(cli, "_revision", lambda: "abc1234")
    monkeypatch.setattr(cli, "_git", lambda *_a: "def5678")

    result = runner.invoke(cli.app, ["eval", "report", "--out-dir", str(tmp_path)])

    assert result.exit_code == 1
    assert "failing scenarios: policy-return-window" in result.output
    (md,) = tmp_path.glob("tier1-*.md")
    assert "- `policy-return-window`: expect:window" in md.read_text("utf-8")


def test_the_report_refuses_a_broken_scenario_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(cli.subprocess, "run", FakeRun(returncode=4))

    result = runner.invoke(cli.app, ["eval", "report", "--out-dir", str(tmp_path)])

    assert result.exit_code == 4
    assert not list(tmp_path.glob("tier1-*"))
