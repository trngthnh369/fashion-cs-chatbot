"""Reranker bake-off (Phase 3.x): can a local cross-encoder close the unaccented gap?

Dev split only; the test split stays unscored. The real hybrid path runs once
(``retrieval_eval.collect`` with the committed embedding cache and fusion), then
each candidate scores every (query, kb chunk) pair once; the scores are saved, and
every ordering below is derived from that file, so a large model runs one time.
The served list of a policy/FAQ record with evidence is re-ordered; decisions
(answer, clarify, abstain) keep the committed thresholds and signals, and product
records keep the fused order. Metrics and the gate are ``retrieval_eval.score``,
``gate`` and ``regressions`` unchanged.

Orderings ("arms"):

- ``top8``: the fused top 8 re-ordered (the plan's design, 3.4);
- ``corpus``: every kb chunk in force on the item's date (69 chunks), re-ordered;
- ``corpus_folded``: as ``corpus``, but an unaccented-mode query reads accent-free
  documents (does the model read unaccented Vietnamese better against folded text?);
- ``*_unaccented_only``: the same, applied only to unaccented-mode queries; every
  other query keeps the fused order, so accented and English cannot move.

The pass rule is fixed before any score is seen (``CLOSING_RULE``).
"""

from __future__ import annotations

import gc
import hashlib
import json
import sys
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime
from functools import partial
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np

from fashioncs.eval.bakeoff import in_force
from fashioncs.eval.context import ROUTE_DOC_TYPES, EvalContext
from fashioncs.eval.golden import GoldenItem, canonical, canonical_ids
from fashioncs.eval.metrics import p50, p95
from fashioncs.eval.retrieval_eval import (
    GATED_VARIANTS,
    Record,
    apply_fusion,
    gate,
    regressions,
    score,
)
from fashioncs.knowledge.normalize import fold, prepare_query
from fashioncs.retrieval.generations import Thresholds
from fashioncs.retrieval.reranker import SCORE_BATCH, RerankerSpec, Scores
from fashioncs.retrieval.search import TOP_CLAUSES

Form = Literal["accented", "folded"]
Scorer = Callable[[str, Sequence[str]], Scores]


class Model(Protocol):
    def score(self, query: str, docs: Sequence[str], batch: int = ...) -> Scores: ...


class _TimeBudget(Exception):
    pass


ROUTE = "policy_faq"
ADDED_P95_BUDGET_MS = 200.0  # plan 3.9: the optional reranker's p95 budget
LATENCY_PER_VARIANT = 40
LATENCY_WARMUP = 3
FIRST_VARIANT = "no_accent"
# Coordinator decision 2026-11-21: once the no_accent block is scored, a candidate
# whose best arm is still under this no_accent recall@5 stops there.
EARLY_STOP_RECALL = 0.80
EARLY_STOP = (
    "fails the quality half of the pass rule, remaining variants not scored (budget)"
)
DRIFT_BATCH = 32  # the batch the drift diagnostic compares batch 1 against
CHECKPOINT_KEYS = 50  # save the partial score table every 50 queries
REPORT_VARIANTS = (*GATED_VARIANTS, "english")
CLOSING_RULE = (
    "A candidate closes the gap when one ordering, on the dev split: brings "
    "no_accent kb recall@5 to at least 0.90 and MRR to at least 0.75 with a gap of "
    "at most 0.05 to accented; leaves no other metric of any variant worse than the "
    "baseline by more than the gate's 0.005 tolerance; keeps every error budget; and "
    "adds at most 200 ms p95 per query. 'Gate passes' is said only when gate() "
    "returns no failure at all (teencode and typo fail today on their own)."
)


@dataclass(frozen=True, slots=True)
class Arm:
    name: str
    pool: Literal["top8", "corpus"]
    folded_docs: bool
    scope: Literal["all", "unaccented"]


ARMS = (
    Arm("top8", "top8", folded_docs=False, scope="all"),
    Arm("corpus", "corpus", folded_docs=False, scope="all"),
    Arm("corpus_folded", "corpus", folded_docs=True, scope="all"),
    Arm("corpus_unaccented_only", "corpus", folded_docs=False, scope="unaccented"),
    Arm(
        "corpus_folded_unaccented_only",
        "corpus",
        folded_docs=True,
        scope="unaccented",
    ),
)


@dataclass(frozen=True, slots=True)
class Corpus:
    """The policy/FAQ chunks a reranker scores, in one fixed order."""

    clause: tuple[str, ...]  # canonical clause id per chunk
    accented: tuple[str, ...]
    folded: tuple[str, ...]
    chunks: tuple[Any, ...]

    def docs(self, form: Form) -> tuple[str, ...]:
        return self.accented if form == "accented" else self.folded

    def live(self, day: date) -> list[int]:
        return [i for i, c in enumerate(self.chunks) if in_force(c, day)]

    def fingerprint(self) -> str:
        raw = json.dumps([self.clause, self.accented], ensure_ascii=False)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def corpus_of(ctx: EvalContext) -> Corpus:
    types = ROUTE_DOC_TYPES[ROUTE]
    chunks = [c for c in ctx.kb_chunks if c.doc_type in types]
    return Corpus(
        clause=tuple(canonical(c.clause_id) for c in chunks),
        accented=tuple(c.text for c in chunks),
        folded=tuple(fold(c.text) for c in chunks),
        chunks=tuple(chunks),
    )


def query_input(item: GoldenItem, variant: str, ctx: EvalContext) -> str:
    """The text the dense channel embeds (cleaned, teencode expanded)."""
    text = item.variants[variant]
    return prepare_query(text, ctx.teencode, ctx.known_codes).embedding_input


def score_key(form: Form, query: str) -> str:
    return f"{form}\x00{query}"


def scored(record: Record) -> bool:
    """Only policy/FAQ records with evidence read the ranking in any metric."""
    return record.route == ROUTE and bool(record.evidence)


def form_for(arm: Arm, record: Record) -> Form:
    return "folded" if arm.folded_docs and record.mode == "unaccented" else "accented"


def needed_keys(
    records: Sequence[Record], queries: Mapping[str, str]
) -> list[tuple[Form, str]]:
    """Every (document form, query) any arm reads, in a stable order.

    The no_accent variant comes first, then the other unaccented-mode queries, then
    the rest: once the first block is scored, every arm's no_accent cell is exact,
    and that cell alone can settle the pass rule's necessary condition
    (``EARLY_STOP``).
    """
    keys: dict[tuple[Form, str], None] = {}
    ordered = [r for r in records if scored(r) and r.variant == FIRST_VARIANT]
    ordered += [
        r
        for r in records
        if scored(r) and r.variant != FIRST_VARIANT and r.mode == "unaccented"
    ]
    ordered += [
        r
        for r in records
        if scored(r) and r.variant != FIRST_VARIANT and r.mode != "unaccented"
    ]
    for r in ordered:
        keys[("accented", queries[r.key])] = None
        if r.mode == "unaccented":
            keys[("folded", queries[r.key])] = None
    return list(keys)


def arm_keys(
    arm: Arm,
    records: Sequence[Record],
    queries: Mapping[str, str],
    variant: str | None = None,
) -> set[str]:
    """The saved-score keys one arm reads (on one variant, when given)."""
    return {
        score_key(form_for(arm, r), queries[r.key])
        for r in records
        if scored(r)
        and (arm.scope == "all" or r.mode == "unaccented")
        and (variant is None or r.variant == variant)
    }


def reorder(
    record: Record,
    item: GoldenItem,
    arm: Arm,
    corpus: Corpus,
    table: Mapping[str, Scores],
    query: str,
) -> Record:
    """The record with its served list re-ordered by the reranker under ``arm``."""
    if not scored(record):
        return record
    if arm.scope == "unaccented" and record.mode != "unaccented":
        return record
    logits = table[score_key(form_for(arm, record), query)]
    best: dict[str, float] = {}
    for i in corpus.live(item.as_of):
        clause = corpus.clause[i]
        best[clause] = max(best.get(clause, float("-inf")), float(logits[i]))
    if arm.pool == "top8":
        pool = set(record.ranked[:TOP_CLAUSES])
        best = {c: v for c, v in best.items() if c in pool}
    ranked = sorted(best, key=lambda c: (-best[c], c))[:TOP_CLAUSES]
    return replace(record, ranked=tuple(ranked))


def pool_mismatches(
    records: Sequence[Record], items: Mapping[str, GoldenItem], corpus: Corpus
) -> list[str]:
    """Clauses SQL served that the in-memory corpus does not hold on that date."""
    out: list[str] = []
    for r in records:
        if r.route != ROUTE:
            continue
        live = {corpus.clause[i] for i in corpus.live(items[r.query_id].as_of)}
        lists = r.lists
        served = canonical_ids(
            k[1]
            for k in (*lists.dense, *lists.lexical, *lists.lexical_norm, *lists.fuzzy)
        )
        out += [f"{r.key}:{c}" for c in served if c not in live]
    return out


def batch_drift(scorer: Scorer, query: str, docs: Sequence[str]) -> float:
    """Largest logit difference between scoring each doc alone and in one batch."""
    together = scorer(query, docs)
    alone = np.array([scorer(query, [d])[0] for d in docs], dtype=np.float32)
    return float(np.max(np.abs(together - alone)))


def score_table(
    scorer: Scorer,
    corpus: Corpus,
    keys: Sequence[tuple[Form, str]],
    done: Mapping[str, Scores] | None = None,
    checkpoint: Callable[[dict[str, Scores], int, int], None] | None = None,
    every: int = CHECKPOINT_KEYS,
    also_after: Collection[str] = (),
) -> dict[str, Scores]:
    """Scores for every key, resuming from ``done``.

    ``checkpoint(table, scored_now, to_score)`` runs every ``every`` new keys,
    right after the keys in ``also_after`` (a block's last key) and after the last
    one; it saves the partial table, and it may raise to stop.
    """
    table = dict(done or {})
    todo = [(f, q) for f, q in keys if score_key(f, q) not in table]
    for n, (form, query) in enumerate(todo, 1):
        key = score_key(form, query)
        table[key] = scorer(query, corpus.docs(form))
        due = n % every == 0 or n == len(todo) or key in also_after
        if checkpoint is not None and due:
            checkpoint(table, n, len(todo))
    return table


def save_table(
    table: Mapping[str, Scores], path: Path, meta: Mapping[str, Any]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(table)
    np.save(path.with_suffix(".npy"), np.stack([table[k] for k in keys]))
    path.with_suffix(".json").write_text(
        json.dumps({**meta, "keys": keys}, ensure_ascii=False), encoding="utf-8"
    )


def load_table(path: Path, meta: Mapping[str, Any]) -> dict[str, Scores] | None:
    """Saved scores, only when they were made for the same model and corpus."""
    info_path, array_path = path.with_suffix(".json"), path.with_suffix(".npy")
    if not info_path.exists() or not array_path.exists():
        return None
    info = json.loads(info_path.read_text(encoding="utf-8"))
    if any(info.get(k) != v for k, v in meta.items()):
        return None
    matrix = np.load(array_path)
    return {k: matrix[i] for i, k in enumerate(info["keys"])}


def evaluate_arms(
    records: Sequence[Record],
    items: Mapping[str, GoldenItem],
    queries: Mapping[str, str],
    corpus: Corpus,
    table: Mapping[str, Scores],
    thresholds: Mapping[str, Thresholds],
    baseline: Mapping[str, Any],
) -> dict[str, Any]:
    """Metrics per arm.

    An arm whose saved scores are incomplete cannot pass; it keeps the fused order
    where a score is missing, and only its no_accent cell is reported, when that
    variant's scores are complete (``first_variant``).
    """
    out: dict[str, Any] = {}
    for arm in ARMS:
        missing = len(arm_keys(arm, records, queries) - table.keys())
        moved = [
            reorder(r, items[r.query_id], arm, corpus, table, queries[r.key])
            if not scored(r)
            or score_key(form_for(arm, r), queries[r.key]) in table
            or (arm.scope == "unaccented" and r.mode != "unaccented")
            else r
            for r in records
        ]
        metrics = score(moved, thresholds)
        if missing:
            first = arm_keys(arm, records, queries, FIRST_VARIANT) - table.keys()
            cell = summary_rows(metrics)[FIRST_VARIANT] if not first else None
            out[arm.name] = {
                "incomplete": missing,
                "first_variant": cell,
                "closes_gap_quality": False,
            }
            continue
        failures = gate(metrics)
        worse = regressions(metrics, baseline)
        out[arm.name] = {
            "metrics": metrics,
            "failures": failures,
            "regressions": worse,
            "closes_gap_quality": closes_gap(failures, worse),
        }
    return out


def closes_gap(failures: Sequence[str], worse: Sequence[str]) -> bool:
    """The quality half of ``CLOSING_RULE`` (latency is checked separately)."""
    unaccented = {"no_accent.kb_recall5", "no_accent.kb_mrr", "no_accent.variant_gap"}
    budgets = [f for f in failures if f.endswith(("_wrong", "false_abstain"))]
    return not (unaccented & set(failures)) and not budgets and not worse


def latencies(
    scorer: Scorer,
    records: Sequence[Record],
    items: Mapping[str, GoldenItem],
    queries: Mapping[str, str],
    corpus: Corpus,
) -> dict[str, dict[str, float]]:
    """Added time of the top-8 pool per query, one query at a time, per variant.

    The corpus pool is not timed here: scoring one query against the whole corpus
    already takes seconds on this host (``corpus_ms_per_query``), far past the
    200 ms budget (coordinator note 2026-11-21).
    """
    out: dict[str, dict[str, float]] = {}
    for variant in REPORT_VARIANTS:
        rows = [r for r in records if scored(r) and r.variant == variant]
        rows = sorted(rows, key=lambda r: r.key)[:LATENCY_PER_VARIANT]
        ms: list[float] = []
        for i, r in enumerate(rows):
            live = corpus.live(items[r.query_id].as_of)
            top = set(r.ranked[:TOP_CLAUSES])
            texts = [corpus.accented[j] for j in live if corpus.clause[j] in top]
            start = time.perf_counter()
            scorer(queries[r.key], texts)
            if i >= LATENCY_WARMUP:
                ms.append((time.perf_counter() - start) * 1000)
        out[variant] = {
            "p50": round(p50(ms), 1),
            "p95": round(p95(ms), 1),
            "n": len(ms),
        }
    return out


def summary_rows(metrics: Mapping[str, Any]) -> dict[str, dict[str, float]]:
    return {
        v: {
            "kb_recall5": round(metrics["variants"][v]["kb_recall5"]["mean"], 3),
            "kb_mrr": round(metrics["variants"][v]["kb_mrr"]["mean"], 3),
        }
        for v in REPORT_VARIANTS
    }


def run_candidate(
    spec: RerankerSpec,
    make_model: Callable[[RerankerSpec], Model],
    records: Sequence[Record],
    items: Mapping[str, GoldenItem],
    queries: Mapping[str, str],
    corpus: Corpus,
    thresholds: Mapping[str, Thresholds],
    baseline: Mapping[str, Any],
    scores_dir: Path,
    log: Callable[[str], None] = print,
    guard: Callable[[], None] = lambda: None,
    max_seconds: float | None = None,
) -> dict[str, Any]:
    """Score (resuming saved scores), evaluate every complete arm, time the model.

    Scores are taken one pair per run (``SCORE_BATCH``); the drift figure is the
    diagnostic of how far a batch of ``DRIFT_BATCH`` would have moved them.
    ``guard`` runs at every checkpoint and raises to stop (disk floor); past
    ``max_seconds`` of scoring the run stops at the next checkpoint and the arms
    whose scores are complete are still evaluated.
    """
    model = make_model(spec)
    scorer: Scorer = partial(model.score, batch=SCORE_BATCH)
    meta = {
        "model": spec.name,
        "revision": spec.revision,
        "corpus": corpus.fingerprint(),
        "batch": SCORE_BATCH,
    }
    path = scores_dir / spec.name
    keys = needed_keys(records, queries)
    saved = load_table(path, meta) or {}
    first = set().union(*(arm_keys(a, records, queries, FIRST_VARIANT) for a in ARMS))
    block_end = [k for k in map(lambda fq: score_key(*fq), keys) if k in first][-1:]
    started = time.perf_counter()
    stopped: str | None = None
    checked = False

    def early_stop(table: Mapping[str, Scores]) -> None:
        nonlocal checked
        if checked or not first <= table.keys():
            return
        checked = True
        arms = evaluate_arms(
            records, items, queries, corpus, table, thresholds, baseline
        )
        best = max(_first_recall(a) for a in arms.values())
        log(f"{spec.name}: best {FIRST_VARIANT} recall@5 {best:.3f}")
        if best < EARLY_STOP_RECALL and len(table) < len(keys):
            raise _TimeBudget(
                f"{EARLY_STOP}: best {FIRST_VARIANT} recall@5 {best:.3f} is under "
                f"{EARLY_STOP_RECALL} once the {FIRST_VARIANT} block is scored"
            )

    def checkpoint(table: dict[str, Scores], n: int, todo: int) -> None:
        save_table(table, path, meta)
        elapsed = time.perf_counter() - started
        log(
            f"{spec.name}: {len(table)}/{len(keys)} queries scored, "
            f"{elapsed:.0f} s, about {elapsed / n * (todo - n):.0f} s left"
        )
        guard()
        early_stop(table)
        if max_seconds is not None and elapsed > max_seconds and n < todo:
            raise _TimeBudget(f"scoring stopped after {elapsed:.0f} s (budget)")

    before = len(saved)
    try:
        early_stop(saved)
        table = score_table(
            scorer, corpus, keys, saved, checkpoint, also_after=block_end
        )
    except _TimeBudget as exc:
        stopped = str(exc)
        log(stopped)
        table = load_table(path, meta) or saved
    scoring_s = round(time.perf_counter() - started, 1)
    new_keys = len(table) - before
    # One key is one query against the whole live corpus: the corpus pool's cost.
    corpus_ms = round(scoring_s * 1000 / new_keys, 1) if new_keys else None
    probe = next(r for r in records if scored(r))
    drift = batch_drift(
        partial(model.score, batch=DRIFT_BATCH), queries[probe.key], corpus.accented
    )
    arms = evaluate_arms(records, items, queries, corpus, table, thresholds, baseline)
    ram = free_ram_bytes()  # the latency below is only as good as the free RAM
    timing = latencies(scorer, records, items, queries, corpus)
    del scorer, model
    gc.collect()
    return {
        "stopped": stopped,
        "corpus_ms_per_query": corpus_ms,
        "keys_scored": f"{sum(score_key(f, q) in table for f, q in keys)}/{len(keys)}",
        "score_batch": SCORE_BATCH,
        "free_ram_bytes": ram,
        "spec": {
            "name": spec.name,
            "model_id": spec.model_id,
            "revision": spec.revision,
            "onnx_file": spec.onnx_file,
            "source": spec.source,
        },
        "pairs_scored": len(keys) * len(corpus.clause),
        "scoring_seconds": scoring_s,
        "batch_drift": drift,
        "arms": arms,
        "latency_ms": timing,
    }


def verdict(result: Mapping[str, Any]) -> dict[str, Any]:
    """Which arms meet the whole pass rule, latency included."""
    timing = result["latency_ms"]
    top8_p95 = max(timing[v]["p95"] for v in REPORT_VARIANTS)
    # A mean is a lower bound on the p95; unmeasured counts as over budget.
    corpus_ms = result["corpus_ms_per_query"]
    passing = []
    for name, arm in result["arms"].items():
        if "incomplete" in arm:
            continue
        worst = top8_p95 if name == "top8" else corpus_ms
        fast = worst is not None and worst <= ADDED_P95_BUDGET_MS
        if arm["closes_gap_quality"] and fast:
            passing.append(name)
    quality_only = [n for n, a in result["arms"].items() if a["closes_gap_quality"]]
    incomplete = [n for n, a in result["arms"].items() if "incomplete" in a]
    return {
        "passing_arms": passing,
        "quality_only_arms": quality_only,
        "incomplete_arms": incomplete,
    }


def _first_recall(arm: Mapping[str, Any]) -> float:
    """An arm's no_accent recall@5, complete or from its first block."""
    if "incomplete" in arm:
        cell = arm["first_variant"]
        return float(cell["kb_recall5"]) if cell else float("-inf")
    return float(summary_rows(arm["metrics"])[FIRST_VARIANT]["kb_recall5"])


def free_ram_bytes() -> int | None:
    """Free physical memory (Windows only; None elsewhere)."""
    if sys.platform != "win32":
        return None
    import ctypes

    class _Status(ctypes.Structure):
        _fields_ = [
            ("length", ctypes.c_ulong),
            ("load", ctypes.c_ulong),
            ("total_phys", ctypes.c_ulonglong),
            ("avail_phys", ctypes.c_ulonglong),
            ("total_page", ctypes.c_ulonglong),
            ("avail_page", ctypes.c_ulonglong),
            ("total_virtual", ctypes.c_ulonglong),
            ("avail_virtual", ctypes.c_ulonglong),
            ("avail_extended", ctypes.c_ulonglong),
        ]

    status = _Status()
    status.length = ctypes.sizeof(_Status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return None
    return int(status.avail_phys)


def stem_for(today: date | None = None) -> str:
    day = today or datetime.now(UTC).date()
    return f"rerank-bakeoff-{day.isoformat()}"


# --- the run --------------------------------------------------------------------


async def collect_dev(engine: Any, ctx: EvalContext, root: Path) -> dict[str, Any]:
    """One pass of the real hybrid path on dev, with the committed fusion."""
    from fashioncs.db.engine import create_session_factory
    from fashioncs.eval.retrieval_eval import collect
    from fashioncs.retrieval.generations import generation_1
    from fashioncs.retrieval.ops import make_encoder
    from fashioncs.retrieval.search import Retriever, read_pin

    generation = generation_1()
    generation.require_tuned()
    encoder = make_encoder(generation, "cache", root)
    retriever = Retriever(generation, encoder, ctx.teencode, ctx.known_codes)
    sessions = create_session_factory(engine)
    items = ctx.golden.split("dev")
    async with sessions() as session:
        pin = await read_pin(session)
        records = await collect(session, retriever, pin, items)
    fused = apply_fusion(records, generation.fusion)
    by_id = {i.query_id: i for i in items}
    return {
        "records": fused,
        "items": by_id,
        "queries": {
            r.key: query_input(by_id[r.query_id], r.variant, ctx) for r in fused
        },
        "thresholds": generation.thresholds,
        "build_id": pin.build_id,
        "dev_checksum": ctx.golden.checksum("dev"),
    }


def run_all(
    dev: Mapping[str, Any],
    corpus: Corpus,
    specs: Sequence[RerankerSpec],
    root: Path,
    log: Callable[[str], None],
    max_seconds: float | None = None,
) -> dict[str, Any]:
    """Every candidate, smallest first, one download and one model at a time."""
    from fashioncs.retrieval.models import (
        MIN_FREE_AFTER_BYTES,
        DiskBudgetError,
        free_bytes,
        model_dir,
    )
    from fashioncs.retrieval.reranker import OnnxReranker

    records, items, queries = dev["records"], dev["items"], dev["queries"]
    thresholds = dev["thresholds"]
    baseline = score(records, thresholds)
    data: dict[str, Any] = {
        "pass_rule": CLOSING_RULE,
        "split": "dev",
        "dev_checksum": dev["dev_checksum"],
        "build_id": dev["build_id"],
        "corpus_chunks": len(corpus.clause),
        "corpus_fingerprint": corpus.fingerprint(),
        "baseline": {"summary": summary_rows(baseline), "failures": gate(baseline)},
        "pool_mismatches": pool_mismatches(records, items, corpus)[:20],
        "disk": [],
        "candidates": [],
        "stopped": None,
    }

    def disk(event: str) -> int:
        free = free_bytes()
        data["disk"].append({"event": event, "free_bytes": free})
        log(f"{event}: {free / 1e9:.3f} GB free")
        return free

    for spec in specs:
        disk(f"before {spec.name}")
        try:
            path = model_dir(spec)  # the guard refuses a download past the floor
        except DiskBudgetError as exc:
            data["stopped"] = f"{spec.name}: {exc}"
            log(data["stopped"])
            break
        if disk(f"after download {spec.name}") < MIN_FREE_AFTER_BYTES:
            data["stopped"] = f"{spec.name}: free space under the floor after download"
            break

        def make(s: RerankerSpec, where: Path = path) -> Model:
            return OnnxReranker(s, where)

        def guard(name: str = spec.name) -> None:
            if free_bytes() < MIN_FREE_AFTER_BYTES:
                raise DiskBudgetError(f"{name}: free space under the floor mid-run")

        try:
            result = run_candidate(
                spec,
                make,
                records,
                items,
                queries,
                corpus,
                thresholds,
                baseline,
                root / ".claude" / "artifacts" / "rerank-bakeoff",
                log=log,
                guard=guard,
                max_seconds=max_seconds,
            )
        except DiskBudgetError as exc:
            data["stopped"] = str(exc)  # the partial scores stay saved for a resume
            log(data["stopped"])
            break
        result["verdict"] = verdict(result)
        for arm in result["arms"].values():
            if "metrics" in arm:
                arm["summary"] = summary_rows(arm.pop("metrics"))
        data["candidates"].append(result)
        log(f"{spec.name}: {result['verdict']}")
        if disk(f"after {spec.name}") < MIN_FREE_AFTER_BYTES:
            data["stopped"] = f"after {spec.name}: free space under the floor"
            break
    return data


def write_report(data: Mapping[str, Any], out_dir: Path, stem: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{stem}.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    lines = [
        f"# Reranker bake-off ({stem})",
        "",
        f"Pass rule (fixed before scoring): {data['pass_rule']}",
        "",
        f"Dev split only; {data['corpus_chunks']} policy/FAQ chunks; build "
        f"`{data['build_id']}`; recall@5 / MRR on kb answerable queries.",
        "",
        "| Ordering | " + " | ".join(REPORT_VARIANTS) + " |",
        "|---|" + "---|" * len(REPORT_VARIANTS),
        _row("baseline (fused)", data["baseline"]["summary"]),
    ]
    for cand in data["candidates"]:
        for name, arm in cand["arms"].items():
            label = f"{cand['spec']['name']} {name}"
            if "summary" in arm:
                lines.append(_row(label, arm["summary"]))
            else:
                first = arm["first_variant"]
                blank = [
                    f"{first['kb_recall5']:.3f} / {first['kb_mrr']:.3f}"
                    if first and v == FIRST_VARIANT
                    else "not scored"
                    for v in REPORT_VARIANTS
                ]
                missing = arm["incomplete"]
                lines.append(
                    f"| {label} ({missing} keys missing) | " + " | ".join(blank) + " |"
                )
    lines += [
        "",
        "Added latency of the top-8 pool per query, one query at a time, one pair "
        "per run, ms p50 / p95; the last column is the mean time to score one query "
        "against the whole corpus, a lower bound on that pool's p95. Free RAM at "
        "timing is listed per model in the verdicts.",
        "",
        "| Model | " + " | ".join(REPORT_VARIANTS) + " | corpus (mean) |",
        "|---|" + "---|" * (len(REPORT_VARIANTS) + 1),
    ]
    for cand in data["candidates"]:
        cells = [
            f"{t['p50']}/{t['p95']}"
            for t in (cand["latency_ms"][v] for v in REPORT_VARIANTS)
        ]
        corpus_ms = cand["corpus_ms_per_query"]
        cells.append("not measured" if corpus_ms is None else f"{corpus_ms}")
        lines.append(f"| {cand['spec']['name']} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "On this 8 GB host, scoring one query against the whole corpus takes "
        "seconds (the corpus column), so the corpus arms cannot meet the 200 ms "
        "budget whatever their quality; only the top8 arm is a live option "
        "(coordinator note 2026-11-21).",
    ]
    lines += ["", "Verdicts:", ""]
    for cand in data["candidates"]:
        v = cand["verdict"]
        ram = cand["free_ram_bytes"]
        ram_text = "unknown" if ram is None else f"{ram / 1e9:.2f} GB"
        lines.append(
            f"- {cand['spec']['name']}: passing {v['passing_arms'] or 'none'}; "
            f"quality only {v['quality_only_arms'] or 'none'}; incomplete "
            f"{v['incomplete_arms'] or 'none'}; scored one pair per run, "
            f"{cand['keys_scored']} queries in {cand['scoring_seconds']} s; "
            f"batch-{DRIFT_BATCH} drift (diagnostic) {cand['batch_drift']:.2f} logits; "
            f"free RAM at timing {ram_text}."
        )
        if cand["stopped"]:
            lines.append(f"  - {cand['stopped']}")
    failures = ", ".join(data["baseline"]["failures"])
    lines.append(f"- Baseline gate failures: {failures}.")
    mismatches = len(data["pool_mismatches"])
    lines.append(f"- Pool mismatches (SQL clause not in the corpus): {mismatches}.")
    if data["stopped"]:
        lines.append(f"- Stopped: {data['stopped']}")
    path = out_dir / f"{stem}.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _row(label: str, summary: Mapping[str, Mapping[str, float]]) -> str:
    cells = [
        f"{summary[v]['kb_recall5']:.3f} / {summary[v]['kb_mrr']:.3f}"
        for v in REPORT_VARIANTS
    ]
    return f"| {label} | " + " | ".join(cells) + " |"
