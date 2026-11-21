"""The dev report is a reference; a baseline is written only for a passing gate."""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, cast

import pytest

from fashioncs.retrieval import ops
from fashioncs.retrieval.search import Pin

METRICS = {"variants": {"typo": {"kb_mrr": {"mean": 0.744915}}}}


def _run(
    monkeypatch: pytest.MonkeyPatch,
    root: Path,
    failures: list[str],
    write_baseline: bool = True,
) -> dict[str, Any]:
    @asynccontextmanager
    async def session() -> Any:
        yield None

    async def pin(_session: object) -> Pin:
        return Pin("b-test", 1, "src", "cat")

    async def gate(*_args: object) -> tuple[dict[str, Any], list[str], list[str]]:
        return METRICS, failures, ["teencode.kb_mrr"]

    monkeypatch.setattr(ops, "create_session_factory", lambda _e: session)
    monkeypatch.setattr(ops, "read_pin", pin)
    monkeypatch.setattr(ops, "make_encoder", lambda *_a: None)
    monkeypatch.setattr(ops, "_gate", gate)
    report, _ = asyncio.run(
        ops.run_evaluate(
            cast(Any, None),
            cast(Any, None),
            root,
            "cache",
            split="dev",
            write_baseline=write_baseline,
        )
    )
    return report


def test_a_failing_dev_run_is_a_reference_and_writes_no_baseline(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    report = _run(monkeypatch, tmp_path, ["typo.kb_mrr"])

    written = json.loads(
        (tmp_path / "eval/reports/retrieval-g1-dev.json").read_text(encoding="utf-8")
    )
    assert written == report
    assert (report["passing"], report["baseline"]) == (False, False)
    assert report["query_batch"] == 1
    assert not (tmp_path / "eval/baselines").exists()


def test_a_passing_dev_run_writes_the_baseline_when_asked(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    report = _run(monkeypatch, tmp_path, [])

    assert (report["passing"], report["baseline"]) == (True, True)
    baseline = tmp_path / "eval/baselines/retrieval-g1-dev.json"
    assert json.loads(baseline.read_text(encoding="utf-8")) == {
        "variants": {"typo": {"kb_mrr": {"mean": 0.7449}}}
    }


def test_a_passing_dev_run_writes_no_baseline_unless_asked(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    report = _run(monkeypatch, tmp_path, [], write_baseline=False)

    assert (report["passing"], report["baseline"]) == (True, False)
    assert not (tmp_path / "eval/baselines").exists()
