"""The end-to-end gate: refuses without a key or consent, never fakes a verdict."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import pytest
from pydantic import SecretStr
from typer.testing import CliRunner

from engine_support import output
from fashioncs import cli
from fashioncs.config import Settings
from fashioncs.eval import e2e
from fashioncs.eval.e2e import NotMeasured, require_key, restore_all
from fashioncs.eval.golden import Action, GoldenItem, Kind
from fashioncs.eval.retrieval_eval import collect, query_texts
from fashioncs.knowledge.normalize import Teencode, prepare_query
from fashioncs.llm.fake import FakeLLM
from fashioncs.llm.port import LLMTimeout
from fashioncs.retrieval.search import Pin, RankLists

runner = CliRunner()
TEENCODE = Teencode({})


def _keyless() -> Settings:
    # Explicit None: an ambient FASHIONCS_ANTHROPIC_API_KEY must not leak in.
    return Settings(_env_file=None, anthropic_api_key=None)


def _keyed() -> Settings:
    return Settings(_env_file=None, anthropic_api_key=SecretStr("dummy-key-for-test"))


def test_require_key_refuses_without_a_key() -> None:
    with pytest.raises(NotMeasured, match="FASHIONCS_ANTHROPIC_API_KEY"):
        require_key(_keyless())


def test_require_key_accepts_a_key() -> None:
    require_key(_keyed())


class NoClient:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise AssertionError("no model client may be built")


def test_cli_without_a_key_exits_2_and_builds_no_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cli, "get_settings", _keyless)
    monkeypatch.setattr("fashioncs.llm.anthropic_client.AnthropicLLM", NoClient)

    result = runner.invoke(cli.app, ["eval", "e2e", "--yes"])

    assert result.exit_code == 2
    assert "not run, no verdict" in result.output
    assert "passed" not in result.output


def test_cli_with_a_key_but_no_consent_exits_2_before_spending(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cli, "get_settings", _keyed)
    monkeypatch.setattr("fashioncs.llm.anthropic_client.AnthropicLLM", NoClient)

    result = runner.invoke(cli.app, ["eval", "e2e"])

    assert result.exit_code == 2
    assert "--yes" in result.output
    assert "understanding calls" in result.output


async def test_restore_all_keeps_the_accepted_restoration() -> None:
    llm = FakeLLM(script=[output(normalized_query="trả hàng được không")])

    restored = await restore_all(llm, ["tra hang duoc khong"], TEENCODE)

    assert restored == {"tra hang duoc khong": "trả hàng được không"}


async def test_restore_all_retries_a_fallback_once() -> None:
    llm = FakeLLM(
        script=[LLMTimeout("slow"), output(normalized_query="trả hàng được không")]
    )

    restored = await restore_all(llm, ["tra hang duoc khong"], TEENCODE)

    assert restored == {"tra hang duoc khong": "trả hàng được không"}
    assert len(llm.calls) == 2


async def test_restore_all_without_a_model_reading_is_not_measured() -> None:
    llm = FakeLLM(script=[LLMTimeout("slow"), LLMTimeout("slow")])

    with pytest.raises(NotMeasured, match="1 of 1 understanding calls fell back"):
        await restore_all(llm, ["tra hang duoc khong"], TEENCODE)


async def test_restore_all_stops_calling_after_a_query_is_lost(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(e2e, "UNDERSTANDING_CONCURRENCY", 1)
    llm = FakeLLM(script=[LLMTimeout("down"), LLMTimeout("down")])

    with pytest.raises(NotMeasured, match="1 of 2"):
        await restore_all(llm, ["tra hang", "doi size"], TEENCODE)

    assert len(llm.calls) == 2  # both attempts for the first text, none after


def test_require_key_refuses_a_blank_key() -> None:
    with pytest.raises(NotMeasured):
        require_key(Settings(_env_file=None, anthropic_api_key=SecretStr("  ")))


def test_cli_refuses_an_unknown_split_before_asking_to_spend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cli, "get_settings", _keyed)
    monkeypatch.setattr("fashioncs.llm.anthropic_client.AnthropicLLM", NoClient)

    result = runner.invoke(cli.app, ["eval", "e2e", "--split", "../x", "--yes"])

    assert result.exit_code == 2
    assert "unknown split" in result.output


class BrokenEncoder(RuntimeError):
    pass


async def test_run_e2e_checks_the_encoder_before_any_paid_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fashioncs.config import PROJECT_ROOT
    from fashioncs.eval.context import load_context

    def broken(*args: Any) -> Any:
        raise BrokenEncoder("model files missing")

    monkeypatch.setattr(e2e, "make_encoder", broken)
    llm = FakeLLM()

    with pytest.raises(BrokenEncoder):
        await e2e.run_e2e(
            None,  # type: ignore[arg-type]  # never reached
            load_context(PROJECT_ROOT),
            PROJECT_ROOT,
            llm,
            split="dev",
            model="m",
        )

    assert llm.calls == []


async def test_run_e2e_on_an_empty_split_is_not_measured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fashioncs.config import PROJECT_ROOT
    from fashioncs.eval.context import load_context

    monkeypatch.setattr(e2e, "query_texts", lambda items: [])
    llm = FakeLLM()

    with pytest.raises(NotMeasured, match="no golden queries"):
        await e2e.run_e2e(
            None,  # type: ignore[arg-type]  # never reached
            load_context(PROJECT_ROOT),
            PROJECT_ROOT,
            llm,
            split="dev",
            model="m",
        )
    assert llm.calls == []


def _item(**variants: str) -> GoldenItem:
    return GoldenItem(
        query_id="q1",
        group_id="g1",
        family="returns",
        kind=Kind.ANSWERABLE,
        subtype=None,
        query=variants["accented"],
        english="can I return it",
        as_of=date(2026, 11, 20),
        action=Action.ANSWER,
        evidence=("RET-2.1",),
        filters=None,
        revisions={},
        split="dev",
        variants=variants,
    )


class StubRetriever:
    """Records what ``collect`` asks for; returns no rows."""

    def __init__(self) -> None:
        self.normalized: list[str | None] = []

    def mode(self, query: str) -> str:
        return "unaccented" if query.isascii() else "accented"

    async def candidates(self, *args: Any, **kwargs: Any) -> Any:
        self.normalized.append(kwargs["normalized_query"])
        return [], RankLists((), (), (), ()), prepare_query(args[3], TEENCODE)


async def test_collect_embeds_the_restoration_and_takes_its_mode() -> None:
    item = _item(accented="trả hàng", no_accent="tra hang")
    retriever = StubRetriever()
    pin = Pin(build_id="b", generation_id=1, knowledge_hash="k", catalog_hash="c")

    records = await collect(
        None,  # type: ignore[arg-type]  # the stub needs no session
        retriever,  # type: ignore[arg-type]
        pin,
        [item],
        variants=("accented", "no_accent"),
        restored={"trả hàng": None, "tra hang": "trả hàng"},
    )

    assert retriever.normalized == [None, "trả hàng"]
    assert [r.mode for r in records] == ["accented", "accented"]


async def test_collect_refuses_a_query_missing_from_the_restorations() -> None:
    item = _item(accented="trả hàng", no_accent="tra hang")
    pin = Pin(build_id="b", generation_id=1, knowledge_hash="k", catalog_hash="c")

    with pytest.raises(KeyError):
        await collect(
            None,  # type: ignore[arg-type]
            StubRetriever(),  # type: ignore[arg-type]
            pin,
            [item],
            variants=("no_accent",),
            restored={},
        )


def test_query_texts_are_distinct_and_cover_every_variant() -> None:
    item = _item(accented="trả hàng", no_accent="tra hang", typo="trả hàng")

    assert query_texts([item], ("accented", "no_accent", "typo")) == [
        "trả hàng",
        "tra hang",
    ]


class FakeEncoder:
    def encode(self, texts: list[str], kind: str) -> list[list[float]]:
        return [[0.0] for _ in texts]


class FakeSessions:
    """``async with sessions() as session`` yielding nothing (the SQL is stubbed)."""

    def __call__(self) -> FakeSessions:
        return self

    async def __aenter__(self) -> None:
        return None

    async def __aexit__(self, *exc: object) -> None:
        return None


async def test_run_e2e_reads_the_build_before_spending_and_gates_in_full(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import shutil

    from fashioncs.config import PROJECT_ROOT
    from fashioncs.eval.context import load_context

    order: list[str] = []
    pin = Pin(build_id="b", generation_id=1, knowledge_hash="k", catalog_hash="c")

    async def read_pin(session: Any) -> Pin:
        order.append("pin")
        return pin

    async def no_restorations(
        llm: Any, texts: list[str], teencode: Teencode
    ) -> dict[str, str | None]:
        order.append("spend")
        return dict.fromkeys(texts)

    monkeypatch.setattr(e2e, "make_encoder", lambda *args: FakeEncoder())
    monkeypatch.setattr(e2e, "Retriever", lambda *args: StubRetriever())
    monkeypatch.setattr(e2e, "create_session_factory", lambda engine: FakeSessions())
    monkeypatch.setattr(e2e, "read_pin", read_pin)
    monkeypatch.setattr(e2e, "restore_all", no_restorations)
    splits = tmp_path / "eval" / "golden"
    splits.mkdir(parents=True)
    shutil.copy(PROJECT_ROOT / "eval" / "golden" / "splits.json", splits)

    report, failures = await e2e.run_e2e(
        None,  # type: ignore[arg-type]
        load_context(PROJECT_ROOT),
        tmp_path,
        FakeLLM(),
        split="dev",
        model="m",
    )

    assert order == ["pin", "spend"]
    # The strict gate: the floor cells of the deterministic path fail here.
    assert {"no_accent.kb_recall5", "teencode.kb_mrr"} <= set(failures)
    assert report["failures"] == failures
    assert (tmp_path / "eval" / "reports" / "retrieval-e2e-g1-dev.json").exists()
