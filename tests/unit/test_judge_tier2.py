"""The judge on Tier 2 conversations and the transcript export, keyless (7.6)."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml
from pydantic import SecretStr
from sqlalchemy.ext.asyncio import create_async_engine
from typer.testing import CliRunner

from fashioncs import cli
from fashioncs.config import Settings
from fashioncs.eval.judge import (
    DIMENSIONS,
    Judged,
    JudgeScores,
    digest,
    load_calibration,
)
from fashioncs.eval.judge import estimate as judge_estimate
from fashioncs.eval.judge_tier2 import (
    ExportRefused,
    Tier2Judge,
    TranscriptCollector,
    refusal,
    summary,
    transcript_of,
    write_transcripts,
)
from fashioncs.eval.tier2 import CAP_FACTOR
from fashioncs.llm.fake import FakeLLM
from fashioncs.llm.port import LLMRefused, Usage
from fashioncs.llm.pricing import load_prices

PRICES = load_prices()
EVAL_URL = "postgresql+asyncpg://u@127.0.0.1/fashioncs_eval_test"


def _result(
    run: int = 1, aborted: str | None = None, ok: bool = True, family: str = "fam"
) -> Any:
    turns = (
        SimpleNamespace(
            text="Shop ơi đơn LS-90003 tới đâu rồi?",
            reply="Dạ chị cho shop xin 4 số cuối ạ.",
        ),
        SimpleNamespace(text="1234", reply=None),
    )
    return SimpleNamespace(
        scenario=SimpleNamespace(id=f"{family}--Plain", family_id=family),
        run=run,
        turns=turns,
        aborted=aborted,
        verdict=SimpleNamespace(ok=ok),
    )


def _scores(n: int) -> JudgeScores:
    return JudgeScores.model_validate(dict.fromkeys(DIMENSIONS, n))


def test_a_transcript_holds_what_was_sent_and_replied_in_order() -> None:
    t = transcript_of(_result(run=2))

    assert t is not None
    assert t.id == "fam--plain.r2"
    assert [x.role for x in t.turns] == ["customer", "shop", "customer"]
    assert t.turns[2].text == "1234"


def test_the_judge_refuses_without_a_ready_calibration_for_this_judge() -> None:
    model = "claude-sonnet-5-5"
    ready = {"status": "ready", "judge_digest": digest(model)}

    assert refusal(None, model) is not None
    assert "insufficient" in str(refusal({**ready, "status": "insufficient"}, model))
    assert "another judge" in str(refusal(ready, "claude-haiku-5-5"))
    assert refusal(ready, model) is None


@pytest.mark.parametrize(("ok", "score"), [(True, 1), (False, 5)])
async def test_a_judge_score_never_changes_a_verdict(ok: bool, score: int) -> None:
    result = _result(ok=ok)
    hook = Tier2Judge(FakeLLM(script=[_scores(score)]), PRICES, "fake-llm")

    await hook(result)
    out = summary(hook.judged, "fake-llm")

    assert result.verdict.ok is ok
    assert out["average"]["tone"] == score
    assert "verdict" not in sorted(out)
    assert "never changes a verdict" in out["role"]


async def test_an_aborted_run_is_not_judged_and_a_refusal_is_excluded() -> None:
    hook = Tier2Judge(FakeLLM(script=[LLMRefused("no")]), PRICES, "fake-llm")

    assert await hook(_result(aborted="simulator:refused")) == Decimal(0)
    await hook(_result())

    out = summary(hook.judged, "fake-llm")
    assert out["judged"] == 0
    assert out["excluded"] == {"fam--plain.r1": "refused"}
    assert out["target_met"] is False


async def test_the_hook_returns_what_the_judge_spent() -> None:
    priced = Usage(1_000_000, 0, 0, 0, "claude-sonnet-5-5", 1)
    llm = FakeLLM()

    async def structured(_request: Any, _schema: Any) -> Any:
        return SimpleNamespace(content=_scores(4), usage=priced)

    llm.structured = structured  # type: ignore[method-assign]

    assert await Tier2Judge(llm, PRICES, "fake-llm")(_result()) == Decimal("2.00")


async def test_a_failed_judge_call_is_charged_at_the_estimate_not_free() -> None:
    hook = Tier2Judge(FakeLLM(script=[LLMRefused("no")]), PRICES, "claude-sonnet-5-5")

    charged = await hook(_result())

    assert charged == judge_estimate(1, PRICES, "claude-sonnet-5-5")
    assert charged > 0
    assert hook.judged[0].excluded == "refused"


async def test_an_empty_conversation_is_neither_judged_nor_exported() -> None:
    empty = _result()
    empty.turns = (SimpleNamespace(text="", reply=None),)
    hook = Tier2Judge(FakeLLM(script=[]), PRICES, "claude-sonnet-5-5")
    collector = TranscriptCollector(create_async_engine(EVAL_URL))

    assert transcript_of(empty) is None
    assert await hook(empty) == Decimal(0)
    assert await collector(empty) == Decimal(0)
    assert (hook.judged, collector.collected) == ([], [])


def test_a_long_scenario_id_keeps_its_run_apart() -> None:
    long = _result(run=1, family="f" * 80)
    other = _result(run=2, family="f" * 80)

    ids = [transcript_of(r).id for r in (long, other)]  # type: ignore[union-attr]

    assert ids[0] != ids[1]
    assert [i[-3:] for i in ids] == [".r1", ".r2"]
    assert all(len(i) <= 64 for i in ids)


def test_the_target_needs_every_family_at_3_or_more() -> None:
    high = [Judged(f"a{i}", "a", _scores(5), None, None) for i in range(3)]
    low = [Judged("b0", "b", _scores(2), None, None)]

    assert summary(high, "m")["target_met"] is True
    mixed = summary([*high, *low], "m")
    assert mixed["average"]["tone"] == pytest.approx(4.25)
    assert mixed["family_minimum"]["tone"] == 2
    assert mixed["target_met"] is False


@pytest.mark.parametrize(
    ("url", "message"),
    [
        ("postgresql+asyncpg://u@127.0.0.1/fashioncs", "not a \\*_eval_test"),
        ("postgresql+asyncpg://u@127.0.0.1/fashioncs_test", "not a \\*_eval_test"),
        ("postgresql+asyncpg://u@db.example.net/fashioncs_eval_test", "not loopback"),
    ],
)
def test_the_export_refuses_any_database_but_a_local_eval_test_one(
    url: str, message: str
) -> None:
    engine = create_async_engine(url)  # nothing listens there: no connection made

    with pytest.raises(ExportRefused, match=message):
        TranscriptCollector(engine)


async def test_the_export_keeps_every_run_but_the_aborted_ones() -> None:
    collector = TranscriptCollector(create_async_engine(EVAL_URL))

    for result in (_result(1), _result(2), _result(3, aborted="simulator:refused")):
        assert await collector(result) == Decimal(0)

    assert [t.id for t in collector.collected] == ["fam--plain.r1", "fam--plain.r2"]


def test_an_export_is_unlabelled_and_never_overwritten(tmp_path: Path) -> None:
    path = tmp_path / "transcripts" / "labels.yaml"
    transcripts = [transcript_of(_result(1)), transcript_of(_result(2))]

    write_transcripts(path, transcripts, "tier2 test")

    calibration = load_calibration(path)
    assert calibration.status == "missing"
    assert calibration.unlabelled == 2
    with pytest.raises(FileExistsError):
        write_transcripts(path, transcripts, "tier2 test")


def test_the_owner_labels_an_export_and_the_loader_reads_it(tmp_path: Path) -> None:
    path = tmp_path / "labels.yaml"
    write_transcripts(path, [transcript_of(_result(1)), transcript_of(_result(2))], "t")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    data["transcripts"][0]["labelled_by"] = "owner"
    data["transcripts"][0]["labels"] = dict.fromkeys(DIMENSIONS, 4)
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")

    calibration = load_calibration(path)

    assert [t.id for t in calibration.transcripts] == ["fam--plain.r1"]
    assert calibration.transcripts[0].labels.of("tone") == 4
    assert calibration.unlabelled == 1
    assert calibration.status == "insufficient"


# --- the CLI: eval transcripts, eval local --judge (no run, no key spent) ----------

runner = CliRunner()


@pytest.fixture(autouse=True)
def _export_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(cli, "EXPORT_DIR", tmp_path)


def _keyed() -> Settings:
    return Settings(_env_file=None, anthropic_api_key=SecretStr("sk-test-not-real"))


def _no_run(*_args: object) -> None:
    raise AssertionError("no Tier 2 run may start")


def test_eval_transcripts_never_overwrites_an_export(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    out = tmp_path / "labels.yaml"
    out.write_text("the owner's labels", encoding="utf-8")
    monkeypatch.setattr(cli, "get_settings", _keyed)
    monkeypatch.setattr(cli, "_transcripts", _no_run)

    result = runner.invoke(cli.app, ["eval", "transcripts", "--yes", "--out", str(out)])

    assert result.exit_code == 2
    assert "exists" in result.output
    assert out.read_text(encoding="utf-8") == "the owner's labels"


def test_eval_transcripts_refuses_without_a_key(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(cli, "get_settings", lambda: Settings(_env_file=None))
    monkeypatch.setattr(cli, "_transcripts", _no_run)
    out = tmp_path / "labels.yaml"

    result = runner.invoke(cli.app, ["eval", "transcripts", "--yes", "--out", str(out)])

    assert result.exit_code == 2
    assert "no model key" in result.output


def test_eval_transcripts_estimates_and_waits_for_yes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(cli, "get_settings", _keyed)
    monkeypatch.setattr(cli, "_transcripts", _no_run)
    out = tmp_path / "labels.yaml"

    result = runner.invoke(cli.app, ["eval", "transcripts", "--out", str(out)])

    assert result.exit_code == 2
    assert "estimate:" in result.output
    assert "add --yes" in result.output
    assert not out.exists()


def test_eval_transcripts_writes_the_collected_runs_unlabelled(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    async def collected(*args: Any) -> None:
        args[-1].extend([transcript_of(_result(1)), transcript_of(_result(2))])

    monkeypatch.setattr(cli, "get_settings", _keyed)
    monkeypatch.setattr(cli, "_transcripts", collected)
    out = tmp_path / "labels.yaml"

    result = runner.invoke(cli.app, ["eval", "transcripts", "--yes", "--out", str(out)])

    assert result.exit_code == 0, result.output
    assert "2 written" in result.output
    calibration = load_calibration(out)
    assert (calibration.status, calibration.unlabelled) == ("missing", 2)


def test_eval_transcripts_writes_only_under_its_gitignored_folder(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(cli, "EXPORT_DIR", tmp_path / "transcripts")
    monkeypatch.setattr(cli, "get_settings", _keyed)
    monkeypatch.setattr(cli, "_transcripts", _no_run)
    out = tmp_path / "docs" / "labels.yaml"

    result = runner.invoke(cli.app, ["eval", "transcripts", "--yes", "--out", str(out)])

    assert result.exit_code == 2
    assert "--out must be under" in result.output


def test_eval_transcripts_keeps_what_ran_when_the_run_crashes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    async def crash(*args: Any) -> None:
        args[-1].append(transcript_of(_result(1)))
        raise RuntimeError("the database went away")

    monkeypatch.setattr(cli, "get_settings", _keyed)
    monkeypatch.setattr(cli, "_transcripts", crash)
    out = tmp_path / "labels.yaml"

    result = runner.invoke(cli.app, ["eval", "transcripts", "--yes", "--out", str(out)])

    assert isinstance(result.exception, RuntimeError)
    assert load_calibration(out).unlabelled == 1
    assert "partial: interrupted" in out.read_text(encoding="utf-8")


def test_each_conversation_reaches_the_export_as_it_ends(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    async def two_then_crash(*args: Any) -> Any:
        after = args[-1](create_async_engine(EVAL_URL))  # the real collector
        await after(_result(1))
        await after(_result(2))
        raise RuntimeError("the third conversation crashed")

    monkeypatch.setattr(cli, "get_settings", _keyed)
    monkeypatch.setattr(cli, "_run_tier2", two_then_crash)
    out = tmp_path / "labels.yaml"

    result = runner.invoke(cli.app, ["eval", "transcripts", "--yes", "--out", str(out)])

    assert isinstance(result.exception, RuntimeError)
    assert load_calibration(out).unlabelled == 2


def test_eval_transcripts_writes_nothing_when_nothing_ran(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    async def nothing(*_args: Any) -> str:
        return "stopped at the cap"

    monkeypatch.setattr(cli, "get_settings", _keyed)
    monkeypatch.setattr(cli, "_transcripts", nothing)
    out = tmp_path / "labels.yaml"

    result = runner.invoke(cli.app, ["eval", "transcripts", "--yes", "--out", str(out)])

    assert result.exit_code == 1
    assert "nothing written" in result.output
    assert not out.exists()


def test_eval_transcripts_never_overwrites_a_file_that_appeared_meanwhile(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    out = tmp_path / "labels.yaml"

    async def meanwhile(*args: Any) -> None:
        out.write_text("the owner's labels", encoding="utf-8")
        args[-1].append(transcript_of(_result(1)))

    monkeypatch.setattr(cli, "get_settings", _keyed)
    monkeypatch.setattr(cli, "_transcripts", meanwhile)

    result = runner.invoke(cli.app, ["eval", "transcripts", "--yes", "--out", str(out)])

    assert result.exit_code == 0, result.output
    assert out.read_text(encoding="utf-8") == "the owner's labels"
    assert load_calibration(tmp_path / "labels-2.yaml").unlabelled == 1


def test_eval_transcripts_refuses_a_serving_database_before_any_conversation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    serving = create_async_engine("postgresql+asyncpg://u@127.0.0.1/fashioncs")

    async def run_on_serving(*args: Any) -> Any:
        args[-1](serving)  # the collector, built on the run's engine
        raise AssertionError("a conversation ran")

    monkeypatch.setattr(cli, "get_settings", _keyed)
    monkeypatch.setattr(cli, "_run_tier2", run_on_serving)
    out = tmp_path / "labels.yaml"

    result = runner.invoke(cli.app, ["eval", "transcripts", "--yes", "--out", str(out)])

    assert result.exit_code == 2
    assert "not a *_eval_test database" in result.output
    assert not out.exists()


def test_eval_local_judge_refuses_without_a_calibration_for_this_judge(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    result_file = tmp_path / "calibration-result.json"
    monkeypatch.setattr(cli, "get_settings", _keyed)
    monkeypatch.setattr(cli, "JUDGE_RESULT", result_file)
    monkeypatch.setattr(cli, "_tier2", _no_run)
    args = ["eval", "local", "--yes", "--judge"]

    absent = runner.invoke(cli.app, args)
    result_file.write_text(
        json.dumps({"status": "ready", "judge_digest": digest("another-model")}),
        encoding="utf-8",
    )
    stale = runner.invoke(cli.app, args)

    assert absent.exit_code == 2
    assert "--judge: no calibration result" in absent.output
    assert stale.exit_code == 2
    assert "another judge prompt or model" in stale.output


def test_eval_local_judge_counts_its_spend_in_the_cap(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    model = _keyed().llm_strong_model
    result_file = tmp_path / "calibration-result.json"
    result_file.write_text(
        json.dumps({"status": "ready", "judge_digest": digest(model)}),
        encoding="utf-8",
    )
    seen: list[tuple[Any, ...]] = []

    def stop(*args: Any) -> None:
        seen.append(args)
        raise RuntimeError("stop before any spend")

    monkeypatch.setattr(cli, "get_settings", _keyed)
    monkeypatch.setattr(cli, "JUDGE_RESULT", result_file)
    monkeypatch.setattr(cli, "_tier2", stop)

    runner.invoke(cli.app, ["eval", "local", "--yes", "--runs", "1"])
    judged = runner.invoke(
        cli.app, ["eval", "local", "--yes", "--runs", "1", "--judge"]
    )

    (plain, with_judge) = seen
    conversations = len(plain[1])
    assert "judge: " in judged.output
    assert (plain[7], with_judge[7]) == (False, True)
    assert with_judge[6] - plain[6] == (
        judge_estimate(conversations, PRICES, model) * CAP_FACTOR
    )
