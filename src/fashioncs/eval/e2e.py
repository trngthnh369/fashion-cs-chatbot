"""End-to-end retrieval gate: the understanding step, then retrieval.

Gate re-spec of 2026-11-22 (plan.md, phase-03-rag.md): accent restoration and
teencode belong to the Phase 4 understanding step, so the no_accent and teencode
cells are gated here, end to end, with the same thresholds as everything else.
Each distinct golden query goes through ``engine.understanding.understand`` (one
paid model call), and its accepted restoration is what retrieval embeds, as in
serving. The verdict is ``retrieval_eval.gate`` in full: no floor here.
Phase 4 is done only when this gate passes on dev (``fashioncs eval e2e``).

One difference from serving, on the safe side: ``collect`` scores the decision
from the calibrated signals only, so it skips ``Retriever.retrieve``'s downgrade to
a clarifying question when the raw and restored negations differ (and the optional
reranker, off by default). That downgrade can only turn an answer into a question,
so the difference can overstate the wrongly-answered rates, never hide a failure.

No verdict is ever faked: without an API key, on an empty split, or when an
understanding call still falls back after a retry, the run raises ``NotMeasured``
and reports nothing as passed or failed. What can fail locally (the split, the
encoder) is checked before the first paid call.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy.ext.asyncio import AsyncEngine

from fashioncs.config import Settings
from fashioncs.db.engine import create_session_factory
from fashioncs.engine.understanding import understand
from fashioncs.eval.context import EvalContext
from fashioncs.eval.retrieval_eval import (
    apply_fusion,
    collect,
    gate,
    query_texts,
    score,
)
from fashioncs.knowledge.normalize import Teencode
from fashioncs.llm.port import LLMClient
from fashioncs.retrieval.generations import generation_1
from fashioncs.retrieval.ops import REPORT_DIR, GateFailed, check_splits, make_encoder
from fashioncs.retrieval.search import Retriever, read_pin

SPLITS = ("dev", "test")
UNDERSTANDING_CONCURRENCY = 4
RETRIES = 1  # one more attempt for a query whose understanding call fell back
NO_KEY = (
    "the end-to-end gate calls the understanding model (paid API) and needs "
    "FASHIONCS_ANTHROPIC_API_KEY; not run, no verdict"
)


class NotMeasured(RuntimeError):
    """The end-to-end gate could not be measured; there is no verdict."""


def require_key(settings: Settings) -> None:
    key = settings.anthropic_api_key
    if key is None or not key.get_secret_value().strip():
        raise NotMeasured(NO_KEY)


def require_split(split: str) -> None:
    if split not in SPLITS:
        raise NotMeasured(f"unknown split {split!r}; expected one of {SPLITS}")


async def restore_all(
    llm: LLMClient, texts: Sequence[str], teencode: Teencode
) -> dict[str, str | None]:
    """Each text's accepted accent restoration (None: nothing to restore).

    A text whose call still falls back after ``RETRIES`` makes the whole run
    ``NotMeasured``: scoring it on the raw query would pass for a measurement.
    After the first such text no new call starts (an outage or a bad key would
    otherwise be paid for on every query); calls already running finish.
    """
    slots = asyncio.Semaphore(UNDERSTANDING_CONCURRENCY)
    errors: dict[str, str] = {}

    async def one(text: str) -> str | None:
        async with slots:
            if errors:
                return None
            error = "fallback"
            for _ in range(1 + RETRIES):
                reading = await understand(llm, text, teencode=teencode)
                if reading.source == "model":
                    return reading.restored
                error = reading.error or error
            errors[text] = error
            return None

    restored = await asyncio.gather(*(one(t) for t in texts))
    if errors:
        kinds = sorted(set(errors.values()))
        raise NotMeasured(
            f"{len(errors)} of {len(texts)} understanding calls fell back "
            f"({', '.join(kinds)}); stopped, no verdict"
        )
    return dict(zip(texts, restored, strict=True))


async def run_e2e(
    engine: AsyncEngine,
    ctx: EvalContext,
    root: Path,
    llm: LLMClient,
    *,
    split: str,
    model: str,
) -> tuple[dict[str, Any], list[str]]:
    """Report and gate failures of the end-to-end run on ``split``."""
    require_split(split)
    generation = generation_1()
    generation.require_tuned()
    committed = check_splits(ctx, root)
    if split != "dev" and not committed.get("frozen"):
        raise GateFailed(
            "the test split is scored only after the golden set is frozen "
            "(owner audit of 30 items, plan 3.6)"
        )
    items = ctx.golden.split(split)
    texts = query_texts(items)
    if not texts:
        raise NotMeasured(f"split {split!r} has no golden queries; no verdict")
    # Restored text is not in the committed embedding cache, so the live model
    # embeds it. The encoder, the retriever and the published build are all
    # checked before anything is spent.
    encoder = make_encoder(generation, "live", root)
    await asyncio.to_thread(encoder.encode, [texts[0]], "query")
    retriever = Retriever(generation, encoder, ctx.teencode, ctx.known_codes)
    sessions = create_session_factory(engine)
    async with sessions() as session:
        pin = await read_pin(session)
    restored = await restore_all(llm, texts, ctx.teencode)
    async with sessions() as session:
        records = await collect(session, retriever, pin, items, restored=restored)
    metrics = score(apply_fusion(records, generation.fusion), generation.thresholds)
    failures = gate(metrics)
    report = {
        "kind": "end_to_end",
        "measured_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "generation_id": generation.generation_id,
        "build_id": pin.build_id,
        "split": split,
        "encoder": "live",
        "understanding_model": model,
        "thresholds": {r: asdict(t) for r, t in generation.thresholds.items()},
        "metrics": metrics,
        "failures": failures,
        # Saved for inspection; a re-run pays again (no replay is built).
        "restored": _restored_only(restored),
    }
    out = root / REPORT_DIR / f"retrieval-e2e-g{generation.generation_id}-{split}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, sort_keys=True), encoding="utf-8")
    return report, failures


def _restored_only(restored: Mapping[str, str | None]) -> dict[str, str]:
    return {text: r for text, r in restored.items() if r is not None}
