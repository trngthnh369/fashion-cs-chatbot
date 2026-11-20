"""Embedding bake-off (Phase 3, section 3.5): dense-only, in memory, dev split only.

Each candidate ranks the chunks of the item's route by exact cosine (effective
range and product filters applied first, like the SQL path). Metrics per variant:
recall@5, MRR and nDCG@10 with cluster-bootstrap intervals by ``group_id``, plus
the p95 of a single query embedding on this machine.

Decision rule: the smallest model whose recall@5 paired-difference interval against
the best model reaches zero, and whose query p95 is at most ``MAX_QUERY_P95_MS``.
The primary metric pools the four Vietnamese variants of every dev item that has
evidence; English is reported, not decided on.
"""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

from fashioncs.eval.context import ROUTE_DOC_TYPES, EvalContext
from fashioncs.eval.golden import GoldenItem, Kind, canonical_ids
from fashioncs.eval.metrics import (
    cluster_bootstrap,
    ndcg_at,
    p50,
    p95,
    paired_difference,
    recall_at,
    reciprocal_rank,
)
from fashioncs.knowledge.chunks import Chunk, DocType
from fashioncs.knowledge.normalize import prepare_query
from fashioncs.retrieval.encoder import Encoder, EncoderSpec, Vectors

MAX_QUERY_P95_MS = 100.0
LATENCY_SAMPLES = 100
PRIMARY_VARIANTS = ("accented", "no_accent", "teencode", "typo")
REPORT_VARIANTS = (*PRIMARY_VARIANTS, "english")


def route_of(item: GoldenItem) -> str:
    return "product" if item.kind is Kind.PRODUCT else "policy_faq"


def in_force(chunk: Chunk, day: date) -> bool:
    if chunk.effective_from is None:
        return True
    return chunk.effective_from <= day and (
        chunk.effective_to is None or day < chunk.effective_to
    )


def target_id(chunk: Chunk) -> str:
    return chunk.clause_id


@dataclass
class DenseIndex:
    chunks: list[Chunk]
    vectors: Vectors

    def rank(
        self, query: Vectors, item: GoldenItem, ctx: EvalContext, k: int = 10
    ) -> list[str]:
        types = ROUTE_DOC_TYPES[route_of(item)]
        allowed = [
            i
            for i, c in enumerate(self.chunks)
            if c.doc_type in types
            and in_force(c, item.as_of)
            and (
                c.doc_type is not DocType.PRODUCT
                or ctx.passes_filters(c.clause_id, item.filters, item.as_of)
            )
        ]
        if not allowed:
            return []
        scores = self.vectors[allowed] @ query
        order = np.argsort(-scores, kind="stable")
        ranked: list[str] = []
        for position in order:
            target = target_id(self.chunks[allowed[int(position)]])
            if target not in ranked:
                ranked.append(target)
            if len(ranked) == k:
                break
        return ranked


def _query_inputs(item: GoldenItem, variant: str, ctx: EvalContext) -> str:
    text = item.variants[variant]
    return prepare_query(text, ctx.teencode, ctx.known_codes).embedding_input


def evaluate_model(
    spec: EncoderSpec, encoder: Encoder, ctx: EvalContext, items: Sequence[GoldenItem]
) -> dict[str, Any]:
    chunks = [*ctx.kb_chunks, *ctx.product_chunks]
    doc_vectors = encoder.encode([c.text for c in chunks], "doc")
    index = DenseIndex(chunks, doc_vectors)
    with_evidence = [i for i in items if i.evidence]
    per_variant: dict[str, dict[str, dict[str, float]]] = {}
    for variant in REPORT_VARIANTS:
        inputs = [_query_inputs(i, variant, ctx) for i in with_evidence]
        vectors = encoder.encode(inputs, "query")
        scores: dict[str, dict[str, float]] = {"recall5": {}, "mrr": {}, "ndcg10": {}}
        for item, vector in zip(with_evidence, vectors, strict=True):
            ranked = canonical_ids(index.rank(vector, item, ctx))
            evidence = canonical_ids(item.evidence)
            key = f"{item.query_id}:{variant}"
            scores["recall5"][key] = recall_at(ranked, evidence, 5)
            scores["mrr"][key] = reciprocal_rank(ranked, evidence)
            scores["ndcg10"][key] = ndcg_at(ranked, evidence, 10)
        per_variant[variant] = scores
    latencies = _latencies(encoder, ctx, with_evidence)
    return {"spec": spec, "scores": per_variant, "latency_ms": latencies}


def _latencies(
    encoder: Encoder, ctx: EvalContext, items: Sequence[GoldenItem]
) -> list[float]:
    sample = [_query_inputs(i, "accented", ctx) for i in items[:LATENCY_SAMPLES]]
    encoder.encode(sample[:3], "query")  # warm-up
    out: list[float] = []
    for text in sample:
        start = time.perf_counter()
        encoder.encode([text], "query")
        out.append((time.perf_counter() - start) * 1000)
    return out


def _clusters(items: Sequence[GoldenItem]) -> dict[str, str]:
    return {
        f"{i.query_id}:{v}": f"{i.family}|{i.group_id}"
        for i in items
        for v in REPORT_VARIANTS
    }


def decide(
    results: Sequence[dict[str, Any]], items: Sequence[GoldenItem]
) -> dict[str, Any]:
    clusters = _clusters(items)

    def primary(result: dict[str, Any]) -> dict[str, float]:
        pooled: dict[str, float] = {}
        for variant in PRIMARY_VARIANTS:
            pooled.update(result["scores"][variant]["recall5"])
        return pooled

    pooled = {r["spec"].name: primary(r) for r in results}
    means = {name: sum(v.values()) / len(v) for name, v in pooled.items()}
    best = max(means, key=lambda n: means[n])
    eligible = []
    for result in results:  # ordered smallest first
        name = result["spec"].name
        diff = paired_difference(pooled[name], pooled[best], clusters)
        fast = p95(result["latency_ms"]) <= MAX_QUERY_P95_MS
        overlaps = diff.high >= 0.0
        eligible.append(
            {
                "name": name,
                "diff_vs_best": diff.as_dict(),
                "overlaps_best": overlaps,
                "p95_ok": fast,
            }
        )
    chosen = next(
        (e["name"] for e in eligible if e["overlaps_best"] and e["p95_ok"]), None
    )
    return {"best": best, "chosen": chosen, "candidates": eligible}


def report(
    results: Sequence[dict[str, Any]],
    items: Sequence[GoldenItem],
    decision: dict[str, Any],
) -> dict[str, Any]:
    clusters = _clusters(items)
    models = []
    for result in results:
        spec: EncoderSpec = result["spec"]
        variants = {
            variant: {
                metric: cluster_bootstrap(values, clusters).as_dict()
                for metric, values in result["scores"][variant].items()
            }
            for variant in REPORT_VARIANTS
        }
        latency = result["latency_ms"]
        models.append(
            {
                "name": spec.name,
                "fingerprint": spec.fingerprint(),
                "variants": variants,
                "query_ms": {
                    "p50": round(p50(latency), 1),
                    "p95": round(p95(latency), 1),
                },
            }
        )
    return {
        "items": len([i for i in items if i.evidence]),
        "models": models,
        "decision": decision,
    }


def write_report(data: dict[str, Any], out_dir: Path, stem: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{stem}.json"
    json_path.write_text(
        json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    lines = [
        f"# Embedding bake-off ({stem})",
        "",
        "Dense-only exact cosine on the golden dev split, reduced bake-off: int8 ONNX "
        "weights only (disk budget), no Vietnamese-only model.",
        f"Items with evidence: {data['items']}; "
        "intervals: 95% cluster bootstrap by group.",
        "",
        "| Model | Variant | recall@5 | MRR | nDCG@10 |",
        "|---|---|---|---|---|",
    ]
    for model in data["models"]:
        for variant, metrics in model["variants"].items():
            cells = [
                f"{m['mean']:.3f} [{m['low']:.3f}, {m['high']:.3f}]"
                for m in (metrics["recall5"], metrics["mrr"], metrics["ndcg10"])
            ]
            lines.append(f"| {model['name']} | {variant} | " + " | ".join(cells) + " |")
    lines += ["", "| Model | query p50 ms | query p95 ms |", "|---|---|---|"]
    for model in data["models"]:
        ms = model["query_ms"]
        lines.append(f"| {model['name']} | {ms['p50']} | {ms['p95']} |")
    decision = data["decision"]
    lines += [
        "",
        f"Best pooled recall@5: {decision['best']}. "
        f"Chosen by the rule: {decision['chosen']}.",
        "",
        "| Model | recall@5 diff vs best | reaches best | p95 within budget |",
        "|---|---|---|---|",
    ]
    for c in decision["candidates"]:
        d = c["diff_vs_best"]
        lines.append(
            f"| {c['name']} | {d['mean']:+.3f} [{d['low']:+.3f}, {d['high']:+.3f}] | "
            f"{c['overlaps_best']} | {c['p95_ok']} |"
        )
    md_path = out_dir / f"{stem}.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return md_path


def run_bakeoff(ctx: EvalContext, out_dir: Path, stem: str) -> dict[str, Any]:
    """Run every candidate (smallest first) on the dev split and write the report."""
    import gc

    from fashioncs.retrieval.encoder import OnnxEncoder
    from fashioncs.retrieval.models import CANDIDATES, model_dir

    items = ctx.golden.split("dev")
    results = []
    for spec in CANDIDATES.values():
        encoder = OnnxEncoder(spec, model_dir(spec))
        results.append(evaluate_model(spec, encoder, ctx, items))
        del encoder
        gc.collect()  # one model in memory at a time on a small machine
    decision = decide(results, items)
    data = report(results, items, decision)
    data["dev_checksum"] = ctx.golden.checksum("dev")
    write_report(data, out_dir, stem)
    return data
