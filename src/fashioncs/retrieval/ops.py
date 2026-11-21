"""Index, cache and retrieval-evaluation operations behind the CLI (Phase 3).

- ``index``: build the knowledge index (cache encoder by default, so it is keyless
  and matches CI), run the dev gate pinned to the new build, publish only if it
  passes; ``skip_gate`` publishes over a failed or missing gate, only on a dev or
  test database and with a recorded reason (the gate's failures, when it can be
  measured, are kept in the build's ``eval_report``).
- ``tune``: collect dev records, tune the decision thresholds, write them.
- ``evaluate``: the Tier 1 gate on the dev split, against the committed baseline;
  the test split is refused until the golden set is frozen (owner audit).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import structlog
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from fashioncs.db.engine import create_session_factory
from fashioncs.eval.cache import cache_dir
from fashioncs.eval.context import EvalContext
from fashioncs.eval.retrieval_eval import (
    apply_fusion,
    collect,
    deterministic_gate,
    score,
    tune,
    tune_fusion,
)
from fashioncs.retrieval.encoder import (
    QUERY_BATCH,
    CachedEncoder,
    Encoder,
    OnnxEncoder,
)
from fashioncs.retrieval.generations import (
    THRESHOLDS_DIR,
    Generation,
    generation_1,
)
from fashioncs.retrieval.indexer import (
    BUILDING,
    BuildOutcome,
    build_index,
    publish_build,
)
from fashioncs.retrieval.models import model_dir
from fashioncs.retrieval.search import Pin, Retriever, read_pin

log = structlog.get_logger(__name__)

EncoderKind = Literal["cache", "live"]
BASELINE_DIR = Path("eval/baselines")
REPORT_DIR = Path("eval/reports")
SPLITS_FILE = Path("eval/golden/splits.json")


class GateFailed(RuntimeError):
    pass


def make_encoder(generation: Generation, kind: EncoderKind, root: Path) -> Encoder:
    if kind == "live":
        # 2 intra-op threads beat 4 and 8 in every latency run on this 4-core host.
        return OnnxEncoder(generation.spec, model_dir(generation.spec), threads=2)
    return CachedEncoder(generation.spec, cache_dir(generation, root))


def splits_record(ctx: EvalContext, frozen: bool = False) -> dict[str, Any]:
    golden = ctx.golden
    return {
        "dev_checksum": golden.checksum("dev"),
        "test_checksum": golden.checksum("test"),
        "dev_items": len(golden.split("dev")),
        "test_items": len(golden.split("test")),
        "dropped_by_overlap": len(golden.dropped),
        "frozen": frozen,  # set by hand after the owner audit, never by a tool
    }


def check_splits(ctx: EvalContext, root: Path) -> dict[str, Any]:
    """The golden splits must match the committed checksums (no silent edits)."""
    path = root / SPLITS_FILE
    committed = json.loads(path.read_text(encoding="utf-8"))
    current = splits_record(ctx)
    for key in ("dev_checksum", "test_checksum"):
        if committed[key] != current[key]:
            raise GateFailed(
                f"golden {key} changed ({committed[key][:12]} -> {current[key][:12]}); "
                "re-run `fashioncs eval tune` on dev and commit eval/golden/splits.json"
            )
    return dict(committed)


async def _records(
    sessions: async_sessionmaker[AsyncSession],
    retriever: Retriever,
    pin: Pin,
    ctx: EvalContext,
    split: str,
) -> list[Any]:
    async with sessions() as session:
        return await collect(session, retriever, pin, ctx.golden.split(split))


def _retriever(ctx: EvalContext, generation: Generation, encoder: Encoder) -> Retriever:
    return Retriever(generation, encoder, ctx.teencode, ctx.known_codes)


# A publish over a failed or missing gate is allowed only where a wrong build harms
# no customer (coordinator decision 2026-11-22); prod always needs the gate.
SKIP_GATE_MODES = frozenset({"dev", "test"})


def check_skip_gate(app_mode: str | None, reason: str | None) -> str:
    """The reason to record, or ``GateFailed`` when a skip is not allowed here.

    ``app_mode`` is None when the process never declared one: the settings default
    of ``dev`` says nothing about which database the engine reaches, so a skip
    needs ``FASHIONCS_APP_MODE`` set to dev or test on purpose.
    """
    if app_mode is None:
        raise GateFailed(
            "--skip-gate needs FASHIONCS_APP_MODE set explicitly to dev or test; "
            "the default mode does not say which database this is"
        )
    if app_mode not in SKIP_GATE_MODES:
        raise GateFailed(
            f"--skip-gate publishes only to a dev or test database (app_mode "
            f"{app_mode!r}); a {app_mode} publish needs the gate"
        )
    if reason is None or not reason.strip():
        raise GateFailed("--skip-gate needs --reason, recorded with the build")
    return reason.strip()


def skipped_gate_report(
    reason: str,
    app_mode: str | None,
    metrics: Mapping[str, Any] | None,
    failures: Sequence[str],
    floor: Sequence[str],
) -> dict[str, Any]:
    """What the build log keeps for a publish without a passing gate."""
    return {
        "gate": "skipped",
        "reason": reason,
        "app_mode": app_mode,
        # Measured anyway when the generation is tuned, so the log shows what the
        # gate would have said; None for a first build before tuning.
        "failures": list(failures),
        "floor": list(floor),
        "metrics": _rounded(metrics) if metrics is not None else None,
    }


async def run_index(
    engine: AsyncEngine,
    ctx: EvalContext,
    root: Path,
    encoder_kind: EncoderKind,
    *,
    skip_gate: bool,
    skip_reason: str | None,
    app_mode: str | None,
) -> tuple[BuildOutcome, list[str]]:
    """Build the index and publish it when the gate passes.

    ``skip_gate`` publishes over a failed gate (dev or test only, see
    ``check_skip_gate``). The gate is still measured on a tuned generation and
    its result kept with the build; a build that cannot be measured (a changed
    golden split, a database error) fails loudly instead of publishing blind.
    """
    reason = check_skip_gate(app_mode, skip_reason) if skip_gate else None
    generation = generation_1()
    if not skip_gate:
        generation.require_tuned()
    encoder = make_encoder(generation, encoder_kind, root)
    sessions = create_session_factory(engine)
    now = datetime.now(UTC)
    outcome = await build_index(
        sessions,
        ctx.knowledge,
        generation,
        encoder,
        root / "knowledge" / "teencode.yaml",
        now,
        publish=False,
    )
    if not outcome.created:
        return outcome, []
    pin = await _build_pin(sessions, outcome.build_id, generation.generation_id)
    if reason is not None:
        metrics: dict[str, Any] | None = None
        failures: list[str] = []
        floor: list[str] = []
        if generation.is_tuned():
            metrics, failures, floor = await _gate(
                sessions, ctx, generation, encoder, pin, root
            )
        report = skipped_gate_report(reason, app_mode, metrics, failures, floor)
        log.warning(
            "index_published_without_gate",
            build_id=outcome.build_id,
            reason=reason,
            failures=failures,
        )
        async with sessions.begin() as session:
            await publish_build(
                session, outcome.build_id, generation.generation_id, now, report
            )
        return BuildOutcome(**{**asdict(outcome), "published": True}), []
    metrics, failures, _floor = await _gate(
        sessions, ctx, generation, encoder, pin, root
    )
    if failures:
        return outcome, failures
    async with sessions.begin() as session:
        await publish_build(
            session, outcome.build_id, generation.generation_id, now, metrics
        )
    return BuildOutcome(**{**asdict(outcome), "published": True}), []


async def _build_pin(
    sessions: async_sessionmaker[AsyncSession], build_id: str, generation_id: int
) -> Pin:
    from fashioncs.db.models import IndexBuild

    async with sessions() as session:
        build = await session.get(IndexBuild, build_id)
    if build is None or build.status != BUILDING:
        raise GateFailed(f"build {build_id} is not waiting to be published")
    return Pin(build_id, generation_id, build.source_hash, build.catalog_hash)


async def _gate(
    sessions: async_sessionmaker[AsyncSession],
    ctx: EvalContext,
    generation: Generation,
    encoder: Encoder,
    pin: Pin,
    root: Path,
) -> tuple[dict[str, Any], list[str], list[str]]:
    check_splits(ctx, root)
    retriever = _retriever(ctx, generation, encoder)
    records = apply_fusion(
        await _records(sessions, retriever, pin, ctx, "dev"), generation.fusion
    )
    metrics = score(records, generation.thresholds)
    baseline_path = (
        root / BASELINE_DIR / f"retrieval-g{generation.generation_id}-dev.json"
    )
    baseline = None
    if baseline_path.exists():
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    failures, floor = deterministic_gate(metrics, baseline)
    if floor:
        # Reported, never blocking: the end-to-end gate owns these cells.
        log.info("retrieval_floor", cells=floor)
    return metrics, failures, floor


async def run_tune(
    engine: AsyncEngine, ctx: EvalContext, root: Path, encoder_kind: EncoderKind
) -> dict[str, Any]:
    generation = generation_1()
    encoder = make_encoder(generation, encoder_kind, root)
    sessions = create_session_factory(engine)
    async with sessions() as session:
        pin = await read_pin(session)
    return await tune_generation(sessions, ctx, generation, encoder, pin, root)


async def tune_generation(
    sessions: async_sessionmaker[AsyncSession],
    ctx: EvalContext,
    generation: Generation,
    encoder: Encoder,
    pin: Pin,
    root: Path,
) -> dict[str, Any]:
    """Tune fusion, then thresholds, on dev for ``generation`` at ``pin``.

    Writes ``thresholds/g<generation_id>.json``, so tuning one generation never
    touches another generation's file, and rewrites ``eval/golden/splits.json``
    with the same split (a frozen split is checked first and stays frozen).
    """
    if pin.generation_id != generation.generation_id:
        raise GateFailed(
            f"build {pin.build_id} is generation {pin.generation_id}, "
            f"not {generation.generation_id}"
        )
    records = await _records(
        sessions, _retriever(ctx, generation, encoder), pin, ctx, "dev"
    )
    fusion, fusion_report = tune_fusion(records)
    chosen, report = tune(apply_fusion(records, fusion))
    infeasible = [route for route, r in report.items() if not r["feasible"]]
    if infeasible:
        # Writing would leave g1.json without those routes; keep the old files.
        raise GateFailed(f"no thresholds meet every variant budget on {infeasible}")
    splits_path = root / SPLITS_FILE
    frozen = splits_path.exists() and bool(
        json.loads(splits_path.read_text(encoding="utf-8")).get("frozen")
    )
    if frozen:
        check_splits(ctx, root)  # a frozen set may not change under a re-tune
    payload = {
        "generation_id": generation.generation_id,
        "tuned_on": "dev",
        "dev_checksum": ctx.golden.checksum("dev"),
        "fusion": {key: asdict(f) for key, f in fusion.items()},
        "routes": {route: asdict(t) for route, t in chosen.items()},
        # Not tuned here (phase-03-rag.md): carried so a re-tune never drops it.
        "dense_hub": dict(generation.dense_hub),
        "report": {"fusion": fusion_report, "thresholds": report},
    }
    THRESHOLDS_DIR.mkdir(parents=True, exist_ok=True)
    _write_json(THRESHOLDS_DIR / f"g{generation.generation_id}.json", payload)
    _write_json(splits_path, splits_record(ctx, frozen=frozen))
    return payload


def _write_json(path: Path, payload: Any) -> None:
    """Write via a temp file and rename, so a crash never leaves half a file."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def _rounded(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, 4)
    if isinstance(value, dict):
        return {k: _rounded(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_rounded(v) for v in value]
    return value


async def run_evaluate(
    engine: AsyncEngine,
    ctx: EvalContext,
    root: Path,
    encoder_kind: EncoderKind,
    *,
    split: str,
    write_baseline: bool,
) -> tuple[dict[str, Any], list[str]]:
    generation = generation_1()
    generation.require_tuned()
    if split != "dev":
        committed = check_splits(ctx, root)
        if not committed.get("frozen"):
            raise GateFailed(
                "the test split is scored only after the golden set is frozen "
                "(owner audit of 30 items, plan 3.6)"
            )
    encoder = make_encoder(generation, encoder_kind, root)
    sessions = create_session_factory(engine)
    async with sessions() as session:
        pin = await read_pin(session)
    if split == "dev":
        metrics, failures, floor = await _gate(
            sessions, ctx, generation, encoder, pin, root
        )
    else:
        records = await _records(
            sessions, _retriever(ctx, generation, encoder), pin, ctx, split
        )
        metrics = score(apply_fusion(records, generation.fusion), generation.thresholds)
        failures, floor = deterministic_gate(metrics)
    wrote_baseline = write_baseline and split == "dev" and not failures
    report = {
        "generation_id": generation.generation_id,
        "build_id": pin.build_id,
        "split": split,
        "encoder": encoder_kind,
        "thresholds": {r: asdict(t) for r, t in generation.thresholds.items()},
        "metrics": _rounded(metrics),
        "failures": failures,
        # The deterministic floor (gate re-spec 2026-11-22): reported, not blocking.
        "floor": floor,
        # A reference run, never a baseline, unless the dev gate passed and
        # --write-baseline asked for one (eval/baselines/).
        "passing": not failures,
        "baseline": wrote_baseline,
        # How the scored query vectors were embedded (serving embeds one per call).
        "query_batch": QUERY_BATCH,
    }
    out = root / REPORT_DIR / f"retrieval-g{generation.generation_id}-{split}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, sort_keys=True), encoding="utf-8")
    if wrote_baseline:
        base = root / BASELINE_DIR / f"retrieval-g{generation.generation_id}-dev.json"
        base.parent.mkdir(parents=True, exist_ok=True)
        _write_json(base, _rounded(metrics))
    return report, failures
